"""
CAD-TGNN 简易训练脚本

用法示例：
  # 完整模型（尺度自适应多点采样 + GAT-ChebNetx2 + 门控融合）
  python train.py --mulpts --scale_dist --fusion GF --amp

  # 仅栅格基线（中点采样 + 朴素相加）
  python train.py --fusion add
"""
import os
import argparse
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.default_config import _C
from cadtgnn.CADTGNN import CADTGNN
from evaluator.datasets_CADT_GCN import CADTGCNDataset


def parse_args():
    parser = argparse.ArgumentParser(description="CAD-TGNN training")
    parser.add_argument("--cfg", type=str, default=None, help="yacs yaml 配置文件")
    parser.add_argument("--data_root", type=str, default=None, help="数据根目录")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone", type=str, default=None, choices=["unet", "hrnet48", "unet_down"])
    parser.add_argument("--fusion", type=str, default="GF", choices=["add", "GF"])
    parser.add_argument("--pool", type=str, default="max_avg_cat")
    parser.add_argument("--mulpts", action="store_true", help="启用多点尺度自适应采样")
    parser.add_argument("--scale_dist", action="store_true", help="按长度尺度分布采样")
    parser.add_argument("--max_points", type=int, default=128, help="单图元最大采样点数")
    parser.add_argument("--load_ckpt", type=str, default=None, help="仅加载权重的 checkpoint 路径")
    parser.add_argument("--resume", action="store_true", help="从 load_ckpt 恢复训练状态")
    parser.add_argument("--save_step", type=int, default=50)
    parser.add_argument("--eval_step", type=int, default=10)
    parser.add_argument("--amp", action="store_true", help="启用 FP16 混合精度")
    parser.add_argument("opts", nargs="*", default=[], help="透传给 yacs 的键值对，如 MODEL.BACKBONE unet")
    return parser.parse_args()


def build_cfg(args):
    cfg = _C.clone()
    if args.cfg:
        cfg.merge_from_file(args.cfg)
    if args.opts:
        cfg.merge_from_list(args.opts)

    cfg.defrost()
    cfg.set_new_allowed(True)
    if args.data_root:
        cfg.root = args.data_root
    if args.seed is not None:
        cfg.seed = args.seed
    if args.epochs is not None:
        cfg.epoch = args.epochs
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.backbone is not None:
        cfg.MODEL.BACKBONE = args.backbone
    if "do_clus" not in cfg:
        cfg.do_clus = False
    cfg.freeze()
    return cfg


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_logger(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("cadtgnn")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(os.path.join(log_dir, "train.log"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def build_loaders(cfg, args):
    common = dict(cfg=cfg, do_norm=cfg.do_norm, enable_edge_features=True,
                  is_mulpts_sampling=args.mulpts, scale_dist_sampling=args.scale_dist)
    train_set = CADTGCNDataset(split="training", **common)
    val_set = CADTGCNDataset(split="val", **common)
    # 现有 Dataset 未初始化该属性，这里补上，供多点采样使用
    train_set.maxpoint, val_set.maxpoint = args.max_points, args.max_points

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.WORKERS, collate_fn=train_set.collate_fn,
                              drop_last=False)
    val_loader = DataLoader(val_set, batch_size=cfg.test_batch_size, shuffle=False,
                            num_workers=cfg.WORKERS, collate_fn=val_set.collate_fn)
    return train_loader, val_loader


def run_model(model, batch, device):
    datas = batch["graph"].to(device)
    image, xy, target, nns, mulpts_coords, _ = batch["tensor"]
    image = image.to(device)
    xy = xy.to(device)
    target = target.to(device)
    nns = nns.to(device)

    placeholder = isinstance(mulpts_coords, (list, tuple)) and \
        len(mulpts_coords) > 0 and isinstance(mulpts_coords[0], str)
    if placeholder or mulpts_coords is None:
        pred = model(image, xy, nns, datas)
    else:
        coords = [c.to(device) if torch.is_tensor(c) else c for c in mulpts_coords]
        pred = model(image, xy, nns, datas, mulpts_coords=coords)
    return pred, target


def validate(model, loader, device, n_c):
    model.eval()
    tp = gt_cnt = pred_cnt = 0
    with torch.no_grad():
        for batch in loader:
            pred, target = run_model(model, batch, device)
            choice = pred.contiguous().view(-1, n_c).max(1)[1]
            target = target.view(-1)
            fg = target != 0                                   # 仅统计前景图元
            gt_cnt += int(fg.sum())
            pred_cnt += int((choice[fg] != 0).sum())
            tp += int(((choice == target) & fg).sum())
    precision = tp / (pred_cnt + 1e-6)
    recall = tp / (gt_cnt + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    model.train()
    return f1, precision, recall


def main():
    args = parse_args()
    cfg = build_cfg(args)
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = build_logger(cfg.log_dir)
    logger.info(f"Config:\n{cfg}")

    train_loader, val_loader = build_loaders(cfg, args)

    model = CADTGNN(cfg,
                    nodes_feats_layer="gatChebNet2Edge",
                    features_fusion=args.fusion,
                    edge_dim=8,
                    is_mulpts_sampling=args.mulpts,
                    pool_method=args.pool).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 betas=cfg.betas, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epoch)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    start_epoch = 0
    os.makedirs(cfg.save_pred_dir, exist_ok=True)
    if args.load_ckpt:
        ckpt = torch.load(args.load_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        if args.resume:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = ckpt["epoch"] + 1
        logger.info(f"Loaded checkpoint: {args.load_ckpt}, start epoch {start_epoch}")

    n_c = cfg.num_class + 1
    best_f1 = 0.0
    for epoch in range(start_epoch, cfg.epoch):
        model.train()
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=args.amp):
                pred, target = run_model(model, batch, device)
                loss = criterion(pred.view(-1, n_c), target.view(-1))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if step % 20 == 0:
                logger.info(f"Epoch [{epoch}/{cfg.epoch}] Step {step} | Loss {loss.item():.4f}")
        scheduler.step()

        if (epoch + 1) % cfg.save_step == 0 or epoch == cfg.epoch - 1:
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict()},
                       os.path.join(cfg.save_pred_dir, f"ckpt_epoch{epoch}.pth"))

        if (epoch + 1) % args.eval_step == 0 or epoch == cfg.epoch - 1:
            f1, precision, recall = validate(model, val_loader, device, n_c)
            logger.info(f"[Val] Epoch {epoch} | P {precision:.4f} R {recall:.4f} F1 {f1:.4f}")
            if f1 > best_f1:
                best_f1 = f1
                torch.save({"epoch": epoch, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict()},
                           os.path.join(cfg.save_pred_dir, "best_model.pth"))

    logger.info(f"Training finished. Best validation F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
