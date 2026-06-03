import torch
import argparse


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=str)
    parser.add_argument("target", type=str)
    parser.add_argument("path", type=str)
    args = parser.parse_args()

    state_dict = torch.load(args.src, weights_only=False)
    state_dict["cfg"]["model_config"][1].tokenizer_path = args.path
    torch.save(state_dict, args.target)
