import ray


@ray.remote(num_gpus=1, num_cpus=1)
class GPUWorker:

    def run(self):
        import os
        import torch

        x = torch.randn(
            1024, 1024,
            device="cuda",
            dtype=torch.bfloat16
        )

        y = x @ x.T

        return {
            "gpu": torch.cuda.get_device_name(0),
            "visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES"
            ),
            "shape": list(y.shape),
            "finite": torch.isfinite(y).all().item()
        }


if __name__ == "__main__":

    ray.init(
        num_cpus=4,
        num_gpus=1,
        include_dashboard=False
    )

    try:
        worker = GPUWorker.remote()
        result = ray.get(worker.run.remote())

        print(result)

        assert result["finite"]

        print("Ray GPU Worker Test Passed")

    finally:
        ray.shutdown()
