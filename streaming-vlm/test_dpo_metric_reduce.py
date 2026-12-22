from pathlib import Path
import json
import os
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from train_dpo import metric_totals
from streaming_vlm.utils.training_model import publish_final


def rank_test(rank, rendezvous):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1")
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method="file://" + rendezvous)
    group = dist.new_group(backend="gloo")
    try:
        # Unequal sample counts: sum first, divide by the global count later.
        vals = [torch.tensor(2.+rank), torch.tensor(1.+rank)]
        result = metric_totals(vals, cpu_group=group)
        assert result.device.type == "cpu" and result.tolist() == [5.,3.]
        # Simulate a sharded collective save: both ranks must enter the same staging directory.
        from accelerate import Accelerator
        root = Path(rendezvous).parent
        def save(path):
            path = Path(path)
            assert not (root / "final").exists()
            (path / f"shard-{rank}").write_bytes(b"weights")
            if rank == 0:
                for name in ("config", "preprocessor_config", "tokenizer_config"):
                    (path / f"{name}.json").write_text("{}")
                (path / "model.safetensors.index.json").write_text(json.dumps(
                    {"weight_map": {"a": "shard-0", "b": "shard-1"}}))
        publish_final(SimpleNamespace(args=SimpleNamespace(output_dir=root), accelerator=Accelerator(cpu=True),
                                      is_world_process_zero=lambda: rank == 0, save_model=save))
        dist.barrier()
        assert all((root / "final" / f"shard-{r}").is_file() for r in range(2))
    finally:
        dist.destroy_process_group(group)
        dist.destroy_process_group()


class DPOMetricReductionTest(unittest.TestCase):
    def test_two_process_cpu_sum_and_collective_export(self):
        with tempfile.TemporaryDirectory() as d:
            mp.spawn(rank_test, args=(str(Path(d)/"rdzv"),), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
