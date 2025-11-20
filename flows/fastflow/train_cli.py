import argparse
import copy
import json
from pathlib import Path

from torch.utils.data import DataLoader

from app.ai.datasets.tile_dataset import TilePatchDataset
from app.ai.pipelines.fastflow_trainers import FastFlowTrainer
from app.core.constants import DEFAULT_FAST_FLOW_CONFIGS, DEFAULT_INPUT_SIZE, DEFAULT_BACKBONE, DEFAULT_PATCH_SIZE
from app.core.enums import LearnMethod, Screen, StatusCode
from app.core.loggers import get_app_logger
from app.pipe.pipe_utils import get_pipe_client

logger = get_app_logger()


def parse_args():
    """Parses command-line arguments for the training script."""
    parser = argparse.ArgumentParser(description="Script to train a FastFlow model.")

    parser.add_argument('--data_root',
                        type=str,
                        required=True,
                        help='Path to the root directory containing the datasets.')

    parser.add_argument('--learn_method',
                        required=True,
                        type=int,
                        default=LearnMethod.PATCH,
                        help="Learner method for training. 0:patch 1: parallel")
    parser.add_argument('--m1_input_size',
                        required=True,
                        type=int,
                        default=DEFAULT_INPUT_SIZE,
                        help="Model input size 1.")
    parser.add_argument('--m1_patch_size',
                        required=True,
                        type=int,
                        default=DEFAULT_PATCH_SIZE,
                        help="Patch size 1 of datasets")
    parser.add_argument('--m1_weight_path',
                        type=str,
                        required=True,
                        default=r"tile_ip_448_pt_448.pth",
                        help='Path to save the trained model weights.')

    parser.add_argument('--m2_input_size',
                        type=int,
                        default=DEFAULT_INPUT_SIZE,
                        help="Model input size 2.")
    parser.add_argument('--m2_patch_size',
                        type=int,
                        help="Patch size 2 of datasets")
    parser.add_argument('--m2_weight_path',
                        type=str,
                        default=r"tile_ip_448_pt_672.pth",
                        help='Path to save the trained model weights.')

    parser.add_argument('--backbone',
                        type=str,
                        default=DEFAULT_BACKBONE,
                        help="The name of the backbone to use. E.g., 'resnet18', 'wide_resnet50_2'.")
    parser.add_argument('--epochs',
                        type=int,
                        default=5,
                        help='Number of epochs for training.')
    parser.add_argument('--batch_size',
                        type=int,
                        default=5,
                        help='Batch size for training.')
    parser.add_argument('--logs_dir',
                        type=str,
                        default=None,
                        help='Directory to save logs.')

    return parser.parse_args()


def validate_args(args):
    """Validate command line arguments."""
    if args.learn_method not in [LearnMethod.PATCH, LearnMethod.PARALLEL]:
        raise ValueError(f"Mode must be either 0: Patch or 1:Parallel.'")

    # Validate basic parameters
    if args.m1_input_size <= 0 or args.m1_patch_size <= 0:
        raise ValueError("Model 1 input size and patch size must be positive")

    if args.epochs <= 0:
        raise ValueError("Epochs must be positive")

    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive")

    # Validate parallel mode requirements
    if args.learn_method == LearnMethod.PARALLEL:
        required_args = [args.m2_input_size, args.m2_patch_size, args.m2_weight_path]
        if not all(arg is not None for arg in required_args):
            raise ValueError(
                f"'Parallel' mode requires: --m2_input_size, --m2_patch_size, and --m2_weight_path"
            )

        if args.m2_input_size <= 0 or args.m2_patch_size <= 0:
            raise ValueError("Model 2 input size and patch size must be positive")


def create_model_config(backbone_name: str, input_size: int, logs_dir: str = None, pipe_client=None) -> dict:
    """Create model configuration with given parameters."""
    model_config = copy.deepcopy(DEFAULT_FAST_FLOW_CONFIGS)
    model_config['backbone'] = backbone_name
    model_config['input_size'] = input_size
    model_config['client'] = pipe_client

    if logs_dir:
        logs_path = Path(logs_dir)
        logs_path.mkdir(parents=True, exist_ok=True)
        model_config['log_dir'] = logs_path

    return model_config


def run_training_session(
        model_config: dict,
        dataset_dir: Path,
        weight_path: Path,
        patch_size: int,
        batch_size: int,
        epochs: int,

):
    """
    Initializes and runs a single training session for the FastFlow model.
    """
    logger.info(f"\n=== Starting Training ===")
    logger.info(f"Training config: {json.dumps(model_config, indent=2, default=str)}")
    logger.info(f"Dataset directory: {dataset_dir}")
    logger.info(f"Weight save path: {weight_path}")
    logger.info(f"Patch size: {patch_size}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Epochs: {epochs}")
    train_dataset = TilePatchDataset(
        data_dir=str(dataset_dir),
        train=True,
        image_size=model_config['input_size'],
        patch_size=patch_size
    )
    if len(train_dataset) == 0:
        raise ValueError(f"No training data found in {dataset_dir}")
    global_size = train_dataset.global_size
    logger.info(f"Global size: {global_size}")
    logger.info(f"Train dataset size:{len(train_dataset)}")
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=False,
        num_workers=0,
        persistent_workers=False
    )
    try:
        trainer = FastFlowTrainer.load_trainer(model_config)
        trainer.fit(
            train_dataloader,
            epochs=epochs
        )
        trainer.save_model(str(weight_path), global_size)
        logger.info("--- Training complete ---")
    except Exception as e:
        logger.error(e, exc_info=True)
        raise


def run_patch_training(pipe_client, args):
    """Run single patch model training."""
    logger.info(f"\nStarting PATCH training mode")
    if pipe_client:
        pipe_client.send(
            screen=Screen.SCREEN_C_2,
            status_code="D013"
        )

    data_root = Path(args.data_root)
    weight_path = Path(args.m1_weight_path)

    model_config = create_model_config(
        backbone_name=args.backbone,
        input_size=args.m1_input_size,
        logs_dir=args.logs_dir,
        pipe_client=pipe_client
    )

    run_training_session(
        model_config=model_config,
        dataset_dir=data_root,
        weight_path=weight_path,
        patch_size=args.m1_patch_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
    if pipe_client:
        pipe_client.send(
            screen=Screen.SCREEN_C_2,
            status_code="D015"
        )
        pipe_client.close()


def run_parallel_training(pipe_client, args):
    """Run parallel dual model training."""
    logger.info(f"\nStarting PARALLEL training mode")
    if pipe_client:
        pipe_client.send(
            screen=Screen.SCREEN_C_2,
            status_code="D013"
        )

    data_root = Path(args.data_root)

    # Train Model 1
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING MODEL 1")
    logger.info("=" * 60)

    model_config_1 = create_model_config(
        backbone_name=args.backbone,
        input_size=args.m1_input_size,
        logs_dir=args.logs_dir,
        pipe_client=pipe_client
    )

    run_training_session(
        model_config=model_config_1,
        dataset_dir=data_root,
        weight_path=Path(args.m1_weight_path),
        patch_size=args.m1_patch_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )

    # Train Model 2
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING MODEL 2")
    logger.info("=" * 60)

    model_config_2 = create_model_config(
        backbone_name=args.backbone,
        input_size=args.m2_input_size,
        logs_dir=args.logs_dir,
        pipe_client=pipe_client
    )

    run_training_session(
        model_config=model_config_2,
        dataset_dir=data_root,
        weight_path=Path(args.m2_weight_path),
        patch_size=args.m2_patch_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
    if pipe_client:
        pipe_client.send(
            screen=Screen.SCREEN_C_2,
            status_code="D015"
        )
        pipe_client.close()


def main(pipe_client):
    """Main function to execute the training process."""
    args = parse_args()

    validate_args(args)

    logger.info(f"Training mode: {args.learn_method}")
    logger.info(f"Backbone: {args.backbone}")
    logger.info(f"Data root: {args.data_root}")

    learn_method = args.learn_method

    if learn_method == LearnMethod.PATCH:
        run_patch_training(pipe_client, args)
    elif learn_method == LearnMethod.PARALLEL:
        run_parallel_training(pipe_client, args)
    else:
        logger.warning("Invalid learn_method")


if __name__ == '__main__':
    client = get_pipe_client()
    try:
        main(client)
    except Exception as ex:
        import traceback

        logger.warning(f"\nA CRITICAL ERROR OCCURRED: {ex}")
        traceback.print_exc()
        if client:
            client.send(
                screen=Screen.SCREEN_C_2,
                status_code=StatusCode.ERROR_EXCEPTION,
                message=str(ex)
            )
    finally:
        logger.info("\nAll processes have completed.")
