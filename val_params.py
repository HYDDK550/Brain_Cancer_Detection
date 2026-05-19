import argparse
import torch

from models import model_dict

try:
    from torchinfo import summary
except ImportError:  # torchinfo 是可选依赖，用于逐层统计
    summary = None

try:
    from thop import profile
    HAS_THOP = True
except ImportError:  # thop 是可选依赖，用于 FLOPs 统计
    HAS_THOP = False


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect model architecture and compute basic stats")
    parser.add_argument("--model_names", type=str, default="resnet18", help="Model key in models/model_dict")
    parser.add_argument("--classes_num", type=int, default=2, help="Number of classes for the classifier head")
    parser.add_argument("--weights", type=str, default=None, help="Optional checkpoint path to load")
    parser.add_argument(
        "--input_size",
        type=int,
        nargs="+",
        default=[1, 3, 224, 224],
        help="Input size as [N, C, H, W] used for FLOPs/summary",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inspection (cuda or cpu)",
    )
    parser.add_argument("--use_thop", action="store_true", help="Also compute FLOPs via thop if installed")
    return parser.parse_args()


def build_model(args):
    device = torch.device(args.device)
    if args.model_names not in model_dict:
        raise ValueError(f"Unknown model name {args.model_names}, choose from {list(model_dict.keys())}")

    model = model_dict[args.model_names](num_classes=args.classes_num)
    model.to(device)

    if args.weights:
        state = torch.load(args.weights, map_location=device)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=False)
        print(f"Loaded weights from {args.weights}")

    return model, device


def parameter_stats(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_torchinfo(model, input_size, device):
    if summary is None:
        print("torchinfo not installed: pip install torchinfo for per-layer table")
        return None

    # torchinfo 给出逐层输出、参数量和乘加次数，便于快速排查模型结构
    # depth=None 触发旧版 torchinfo 的 bug，显式给一个较大的整数深度
    info = summary(
        model,
        input_size=tuple(input_size),
        col_names=("input_size", "output_size", "num_params", "mult_adds"),
        depth=64,
        device=device,
        verbose=1,
    )
    print(info)
    return info


def compute_thop(model, input_size, device):
    if not HAS_THOP:
        print("thop not installed: pip install thop to enable FLOPs counting")
        return None

    dummy = torch.randn(*input_size, device=device)
    flops, params = profile(model, inputs=(dummy,), verbose=False)
    return flops, params


def main():
    args = parse_args()
    model, device = build_model(args)
    model.eval()
    input_size = tuple(args.input_size)

    print("\n======== Model Architecture ========")
    print(model)

    total, trainable = parameter_stats(model)
    print("\n======== Parameter Stats ========")
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

    print("\n======== torchinfo Summary ========")
    info = print_torchinfo(model, input_size, device)
    if info is not None and info.total_mult_adds is not None:
        gmacs = info.total_mult_adds / 1e9
        print(f"Total Mult-Adds (torchinfo): {gmacs:.3f} GMACs")

    if args.use_thop:
        print("\n======== thop FLOPs ========")
        thop_stats = compute_thop(model, input_size, device)
        if thop_stats is not None:
            flops, params = thop_stats
            print(f"FLOPs (thop): {flops / 1e9:.3f} GFLOPs")
            print(f"Params (thop): {params / 1e6:.3f} M")


if __name__ == "__main__":
    main()
