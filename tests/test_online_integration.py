"""Exercise the actual MRAD evaluation loop with a synthetic CLIP and caches."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

spec = importlib.util.spec_from_file_location("mrad_test_entry", Path(__file__).parents[1] / "test.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class TinyDataset:
    obj_list = ["a", "b"]

    def __init__(self):
        self.data_all = [{"cls_name": name} for name in self.obj_list for _ in range(7)]

    def __len__(self):
        return len(self.data_all)

    def __getitem__(self, index):
        return dict(self.data_all[index], img=torch.full((3, 10, 10), float(index)),
                    img_mask=torch.zeros(1, 10, 10), anomaly=index % 2)


class TestOnlineIntegration(unittest.TestCase):
    def test_mrad_clip_loop(self):
        args = SimpleNamespace(online=True, online_keep_order=False, online_config=None,
                               seed=123, model_type="mrad-clip", features_list=[6, 12, 18, 24],
                               feature_map_layer=[0, 1, 2, 3], n_ctx=12, t_n_ctx=4, depth=9,
                               image_size=10, device="cpu", data_path="", cache_dir="",
                               dataset="mvtec", save_path="", checkpoint_path="", clip_cache=None,
                               metrics="image-level", k=.7, sigma=0, visulize_bool=False,
                               compute_pixel_aupro=False)
        model = MagicMock()
        x = torch.tensor([1., 0., 0., 0.])
        tokens = x.expand(1, 25, 4).contiguous()
        model.encode_image.return_value = (x[None], [tokens]*4, None, [tokens]*4)
        model.encode_text_learn.return_value = torch.tensor([[[.1, 1., 0., 0.], [0., 1., 0., 0.]]])
        cache = (torch.stack([x, -x]), torch.eye(2))
        image_proj = MagicMock(return_value=(x[None], cache[0]))
        patch_proj = MagicMock(side_effect=lambda z, idx: z)
        learner = MagicMock(return_value=(None, None, None))
        logger = MagicMock()
        checkpoint = dict.fromkeys(["prompt_proj", "prompt_learner", "image_proj", "patch_proj"], {})
        predictions = {}

        def metrics(results, obj, name):
            predictions[obj] = list(results[obj]["pr_sp"])
            return .5

        with patch.multiple(entry, Dataset=lambda **kw: TinyDataset(),
                            get_transform=lambda args: (None, None), get_logger=lambda p: logger,
                            MLP=lambda: image_proj, Projector=lambda *a, **kw: patch_proj,
                            AnomalyCLIP_PromptLearner=lambda *a: learner, AnomalyMLP=MagicMock,
                            build_patch_cache_model=lambda **kw: cache, image_level_metrics=metrics,
                            build_cache_model=lambda **kw: cache, tqdm=lambda x: x), \
             patch.object(entry.AnomalyCLIP_lib, "load", return_value=(model, None)), \
             patch.object(torch, "load", return_value=checkpoint):
            entry.test(args)
            online = predictions.copy()
            args.online = False
            entry.test(args)
        for category in TinyDataset.obj_list:
            self.assertEqual(online[category][0], predictions[category][0])
            self.assertLess(online[category][-1], predictions[category][-1])
            self.assertEqual(len(online[category]), 7)
