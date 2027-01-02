import AnomalyCLIP_lib
import torch
import argparse
import hashlib
import json
from dataclasses import asdict
from online_memory import MemoryConfig, OnlineMemory
from correction_memory import CorrectionConfig, CorrectionMemory
from exchange_memory import ExchangeConfig, ExchangeMemory
from recurrence_memory import RecurrenceConfig, RecurrenceMemory
import torch.nn.functional as F
from models.prompt_learner import AnomalyCLIP_PromptLearner
from utils.loss import FocalLoss, BinaryDiceLoss
from utils.transforms import normalize, get_transform
from utils.dataset import Dataset
from utils.logger import get_logger
from tqdm import tqdm
from models.mlp import AnomalyMLP,MLP,Projector,average_neighbor
from models.attention import NormalFeatureAttention,CrossAttentionPooling
import os
import time
import random
import numpy as np
from tabulate import tabulate
from mrad import build_cache_model,compute_socre,compute_patch_socre,build_patch_cache_model
from utils.visualization import visualizer
from utils.metrics import image_level_metrics, pixel_level_metrics
from scipy.ndimage import gaussian_filter

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def stream_order(dataset, seed):
    """Shuffle within known product boundaries without reading defect labels."""
    rng = random.Random(seed)
    groups = {}
    for index, item in enumerate(dataset.data_all):
        groups.setdefault(item["cls_name"], []).append(index)
    order = []
    for group in groups.values():
        if seed is not None:
            rng.shuffle(group)
        order.extend(group)
    return order


def test(args):
    memory = None
    if args.online:
        if args.model_type != "mrad-clip" or args.feature_map_layer[3] != len(args.features_list) - 1:
            raise ValueError("--online requires mrad-clip and one final matching layer")
        config = {}
        if args.online_config:
            with open(args.online_config, encoding="utf-8") as f:
                config = json.load(f)
        if config.get("mode") == "recurrence":
            config.pop("mode")
            memory = RecurrenceMemory(RecurrenceConfig(**config))
        elif config.get("mode") == "exchange":
            config.pop("mode")
            memory = ExchangeMemory(ExchangeConfig(**config))
        elif config.get("mode") == "correction":
            config.pop("mode")
            memory = CorrectionMemory(CorrectionConfig(**config))
        else:
            memory = OnlineMemory(MemoryConfig(**config))
        current_category = None
    paired = None
    recurrence = isinstance(memory, RecurrenceMemory)
    contextual = isinstance(memory, (ExchangeMemory, RecurrenceMemory))
    if getattr(args, "online_trace", False) and not contextual:
        raise ValueError("--online_trace requires V3 or V4")
    if not contextual and getattr(args, "online_ablation", False):
        if not isinstance(memory, CorrectionMemory):
            raise ValueError("--online_ablation requires --online --online_config configs/online_v2.json")
        from online_ablation import PairedEvaluation
    img_size = args.image_size
    features_list = args.features_list
    dataset_dir = args.data_path
    save_path = args.save_path
    dataset_name = args.dataset
    k = args.k
    if dataset_name == 'mvtec':
        seg_classi = 'mvtec'
        cache_name = 'visa'
    elif dataset_name == 'visa':
        cache_name = 'mvtec'
        seg_classi = 'visa'
    else:
        cache_name ='visa'
        seg_classi = 'mvtec'

    if getattr(args, "source_cache", None):
        cache_name = args.source_cache
        if cache_name == dataset_name.lower():
            raise ValueError("Choose a source cache distinct from the target")
    logger = get_logger(args.save_path)
    device = args.device
    if contextual:
        if recurrence:
            from recurrence_evaluation import RecurrenceEvaluation as Evaluation
        else:
            from exchange_evaluation import ExchangeEvaluation as Evaluation
        logger.info("target=%s source_cache=%s checkpoint=%s", dataset_name, cache_name,
                    args.checkpoint_path)
        paired = Evaluation(args, logger, memory.cfg)
    elif getattr(args, "online_ablation", False):
        paired = PairedEvaluation(args, logger)

    AnomalyCLIP_parameters = {"Prompt_length": args.n_ctx, "learnabel_text_embedding_depth": args.depth, "learnabel_text_embedding_length": args.t_n_ctx}
    
    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details = AnomalyCLIP_parameters,
                                   download_root=args.clip_cache)
    model.eval()
  

    preprocess, target_transform = get_transform(args)
    test_data = Dataset(root=args.data_path, transform=preprocess, target_transform=target_transform, dataset_name = args.dataset)
    # TODO 之后删除
    if getattr(args, "category", None) is not None:
        unknown = set(args.category) - set(test_data.obj_list)
        if unknown:
            raise ValueError(f"Unknown categories: {unknown}")

        test_data.data_all = [
            item for item in test_data.data_all
            if item['cls_name'] in args.category
        ]

        test_data.obj_list = [
            name for name in test_data.obj_list
            if name in args.category
        ]

        test_data.cls_names = test_data.obj_list.copy()
        test_data.length = len(test_data.data_all)

        if test_data.length == 0:
            raise ValueError("No matching test samples found")
        print(f"Testing categories: {test_data.obj_list}")
        print(f"Total test images: {test_data.length}")
    
    order = None
    if memory is not None:
        seed = None if args.online_keep_order else args.seed
        order = stream_order(test_data, seed)
        logger.info("Online memory config=%s shuffle_seed=%s", asdict(memory.cfg), seed)
        logger.info("memory_type=%s", type(memory).__name__)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, sampler=order, shuffle=False)
    # cache_key, cache_value = build_cache_model(load_cache=False, clip_model=model, train_loader_cache=test_dataloader, device=device,dir='~/research/projects/AnomalyCLIP-main/cache_model_visa.pt')
    # mvtec_data = Dataset(root='~/research/datasets/MVTEC', transform=preprocess, target_transform=target_transform, dataset_name = 'mvtec')
    # mvtec_dataloader = torch.utils.data.DataLoader(mvtec_data, batch_size=1, shuffle=True)
    # cache_key, cache_value = build_cache_model(load_cache=False, clip_model=model, train_loader_cache=mvtec_dataloader, device=device,dir='~/research/projects/AnomalyCLIP-main/cache_model_mvtec.pt')

    obj_list = test_data.obj_list

    results = {}
    metrics = {}
    for obj in obj_list:
        results[obj] = {}
        results[obj]['gt_sp'] = []
        results[obj]['pr_sp'] = []
        results[obj]['imgs_masks'] = []
        results[obj]['anomaly_maps'] = []
        metrics[obj] = {}
        metrics[obj]['pixel-auroc'] = 0
        metrics[obj]['pixel-aupro'] = 0
        metrics[obj]['pixel-ap'] = 0
        metrics[obj]['image-auroc'] = 0
        metrics[obj]['image-ap'] = 0

    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), AnomalyCLIP_parameters)
    image_proj = MLP()
    patch_proj = Projector(1024,768,length=2)
    prompt_proj = AnomalyMLP()
    normal_atten = CrossAttentionPooling()

    model_type = args.model_type

    # Only mrad-clip and mrad-ft need to load weights
    if model_type in ['mrad-clip', 'mrad-ft']:
        checkpoint = torch.load(args.checkpoint_path, map_location="cpu")
        image_proj.load_state_dict(checkpoint["image_proj"])
        image_proj.to(device)
        patch_proj.load_state_dict(checkpoint["patch_proj"])
        patch_proj.to(device)

    # Only mrad-clip needs prompt_learner and prompt_proj
    if model_type == 'mrad-clip':
        prompt_learner.load_state_dict(checkpoint["prompt_learner"])
        prompt_learner.to(device)
        prompt_proj.load_state_dict(checkpoint["prompt_proj"])
        prompt_proj.to(device)

    model.to(device)
    model.visual.DAPM_replace(DPAM_layer = 24)

    cache_key, cache_value = build_cache_model(load_cache=True, clip_model=model, train_loader_cache=None, device=device, dir=os.path.join(args.cache_dir, f'cache_model_{cache_name}.pt'))
    cache_keys_patch, cache_values_patch = build_patch_cache_model(load_cache=True, clip_model=model, train_loader_cache=None, device=device, dir=os.path.join(args.cache_dir, f'cache_patch_model_{cache_name}.pt'))
    print(f"cache_key:{cache_key.shape}")
    print(f"cache_keys_patch:{cache_keys_patch.shape}")


    start = time.time()
    for step, items in enumerate(tqdm(test_dataloader)):
        cls_name = items['cls_name']
        if memory is not None:
            if cls_name[0] != current_category:
                memory.reset()
                current_category = cls_name[0]
                if paired is not None:
                    paired.start(current_category)
            # Content, not paths (which can encode defect labels), defines identity.
            uid = hashlib.sha256(items['img'].contiguous().numpy().tobytes()).hexdigest()
        image = items['img'].to(device)
        with torch.no_grad():
            image_features, patch_features,all_cls_tokens,patch_projections = model.encode_image(image, features_list,DPAM_layer=24)

            patch_pojection = patch_projections[3]
            patch_pojection = average_neighbor(patch_pojection)
            patch_pojection = patch_pojection / patch_pojection.norm(dim=-1, keepdim=True)
            patch_f_bia = patch_features[3]
            patch_f_bia = average_neighbor(patch_f_bia)
            patch_f_bia = patch_f_bia / patch_f_bia.norm(dim=-1, keepdim=True)

            # Decide whether to use projection
            use_proj = (model_type != 'mrad-tf')

            seg_logit, patch_f_bia, ori_weight, ft_weight = compute_patch_socre(
                patch_f_bia, cache_keys_patch, cache_values_patch,
                device=device,
                proj=patch_proj if use_proj else None,
                need_mask=False,
                patch_projection=patch_pojection,
                is_mradft=(model_type != 'mrad-clip'),
                use_proj=use_proj
            )
            seg_similarity_map = AnomalyCLIP_lib.get_similarity_map(seg_logit, args.image_size)

            # CLIP image-text alignment (only needed for mrad-clip)
            if model_type == 'mrad-clip':
                bias = prompt_proj(patch_f_bia[:,0,:], patch_f_bia[:,1,:])
                prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None, bias=bias)
                text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            cache_logits, _ = compute_socre(
                image_features, cache_key, cache_value, device,
                proj=image_proj if use_proj else None,
                use_proj=use_proj
            )

            text_probs = cache_logits
            text_probs = text_probs[:, 1]
            anomaly_map_list = []

            for idx, patch_feature in enumerate(patch_projections):
                if idx >= args.feature_map_layer[3]:
                    patch_feature = average_neighbor(patch_feature)
                    patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

                    if model_type == 'mrad-clip':
                        # mrad-clip uses CLIP image-text alignment anomaly_map
                        similarity = AnomalyCLIP_lib.compute_similarity(patch_feature, text_features)
                        if memory is not None:
                            base = similarity
                            if contextual:
                                decision = memory.query(patch_projections[-1], patch_feature,
                                                        text_features, base, seg_logit[..., 1],
                                                        cache_logits[:, 1], uid, args.online_ablation)
                            else:
                                pooled = isinstance(memory, CorrectionMemory)
                                decision = memory.query(patch_feature if pooled else patch_projections[-1],
                                                        base, seg_logit[..., 1], uid)
                            similarity = decision.probabilities
                        similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity, args.image_size)
                        anomaly_map1 = (similarity_map[...,1] + 1 - similarity_map[...,0]) / 2.0
                        anomaly_map_list.append(anomaly_map1)
                    else:
                        # mrad-ft and mrad-tf use seg_similarity_map
                        anomaly_map2 = seg_similarity_map[...,1]
                        anomaly_map_list.append(anomaly_map2)


            anomaly_map = torch.stack(anomaly_map_list)#[1 518 518]
            anomaly_map = torch.stack([torch.from_numpy(gaussian_filter(i, sigma = args.sigma)) for i in anomaly_map.detach().cpu()], dim = 0 )
            
            anomaly_map = anomaly_map.sum(dim = 0)
            map_flat = anomaly_map.flatten()
            topk_values,_ = torch.topk(map_flat, int(map_flat.shape[0]*0.01))
            topk_mean = topk_values.mean()
            text_probs = (1-k)*topk_mean + k*text_probs
            if paired is not None:
                predictions = paired.predict(patch_feature if contextual else patch_projections[-1],
                                             base, seg_logit[..., 1], uid,
                                             decision, cache_logits[:, 1], anomaly_map, text_probs,
                                             **({"raw": patch_projections[-1], "text": text_features}
                                                if recurrence else {}))
            else:
                results[cls_name[0]]['pr_sp'].extend(text_probs.detach().cpu())
                results[cls_name[0]]['anomaly_maps'].append(anomaly_map)
        if memory is not None:
            memory.commit(decision)
            if recurrence:
                logger.info("V4 step=%d category=%s prior=%d duplicate=%d corrected=%d score=%.7f",
                            step, current_category, decision.history, decision.duplicate,
                            (decision.shifts["V4"] > 0).sum().item(), predictions["V4"][1])
            elif contextual:
                drop = base[0, :, 1] - decision.probabilities[0, :, 1]
                logger.info("online step=%d category=%s index=%d prior=%d duplicate=%d "
                            "gate=%.5f corrected=%d drop=%.7f score=%.7f",
                            step, current_category, order[step], decision.history, decision.duplicate,
                            decision.gate, (drop > 0).sum().item(), drop.mean().item(),
                            predictions["V3"][1])
            elif isinstance(memory, CorrectionMemory):
                drop = base[0, :, 1] - decision.probabilities[0, :, 1]
                logger.info("online step=%d category=%s index=%d prior=%d duplicate=%d "
                            "weight=%.5f ordinary=%d recurring=%d blocked=%d "
                            "corrected=%d drop=%.7f max_drop=%.7f score=%.6f",
                            step, current_category, order[step], decision.history, decision.duplicate,
                            decision.weight.mean().item(), decision.ordinary.sum().item(),
                            decision.recurring.sum().item(), decision.blocked.sum().item(),
                            (drop > 0).sum().item(), drop.mean().item(), drop.max().item(),
                            text_probs.item())
            else:
                logger.info("online step=%d category=%s index=%d prior=%d duplicate=%d "
                            "weight=%.5f promoted=%d blocked=%d score=%.6f",
                            step, current_category, order[step], decision.history, decision.duplicate,
                            decision.weight.mean().item(), decision.promote.sum().item(),
                            decision.blocked.sum().item(), text_probs.item())

        # Evaluation only. Neither label nor mask enters the predictor or memory.
        gt_mask = (items['img_mask'] > 0.5).float()
        if paired is not None:
            paired.collect(order[step], predictions, decision, base, items['anomaly'], gt_mask)
        else:
            results[cls_name[0]]['imgs_masks'].append(gt_mask)
            results[cls_name[0]]['gt_sp'].extend(items['anomaly'].detach().cpu())
        if args.visulize_bool:
            visualizer(items['img_path'][0], gt_mask,anomaly_map.detach().cpu().numpy(),save_dir=os.path.join(args.save_path, 'visualization', dataset_name), img_size=args.image_size,data_dir = dataset_dir)
    if paired is not None:
        paired.finish()
        return
    end = time.time()
    print(f"time cost:{end-start}")
    table_ls = []
    image_auroc_list = []
    image_ap_list = []
    pixel_auroc_list = []
    compute_pixel_aupro = args.compute_pixel_aupro
    pixel_aupro_list = [] if compute_pixel_aupro else None
    pixel_f1_list = []
    for obj in tqdm(obj_list):
        table = []
        table.append(obj)
        results[obj]['imgs_masks'] = torch.cat(results[obj]['imgs_masks'])
        results[obj]['anomaly_maps'] = torch.cat(results[obj]['anomaly_maps']).detach().cpu().numpy()
        if args.metrics == 'image-level':
            image_auroc = image_level_metrics(results, obj, "image-auroc")
            image_ap = image_level_metrics(results, obj, "image-ap")
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            table.append(str(np.round(image_ap * 100, decimals=1)))
            image_auroc_list.append(image_auroc)
            image_ap_list.append(image_ap) 
        elif args.metrics == 'pixel-level':
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc")
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            pixel_auroc_list.append(pixel_auroc)
            if compute_pixel_aupro:
                pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro")
                table.append(str(np.round(pixel_aupro * 100, decimals=1)))
                pixel_aupro_list.append(pixel_aupro)
        elif args.metrics == 'image-pixel-level':
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc")
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))         
            pixel_auroc_list.append(pixel_auroc)
            if compute_pixel_aupro:
                pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro")
                table.append(str(np.round(pixel_aupro * 100, decimals=1)))
                pixel_aupro_list.append(pixel_aupro)
            image_auroc = image_level_metrics(results, obj, "image-auroc")
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            image_auroc_list.append(image_auroc)
            image_ap = image_level_metrics(results, obj, "image-ap")
            table.append(str(np.round(image_ap * 100, decimals=1)))
            image_ap_list.append(image_ap) 

        table_ls.append(table)

    if args.metrics == 'image-level':
        # logger
        table_ls.append(['mean', 
                        str(np.round(np.mean(image_auroc_list) * 100, decimals=1)),
                        str(np.round(np.mean(image_ap_list) * 100, decimals=1))])
        results = tabulate(table_ls, headers=['objects', 'image_auroc', 'image_ap'], tablefmt="pipe")
    elif args.metrics == 'pixel-level':
        # logger
        mean_row = ['mean', str(np.round(np.mean(pixel_auroc_list) * 100, decimals=1))]
        headers = ['objects', 'pixel_auroc']
        if compute_pixel_aupro and pixel_aupro_list:
            mean_row.append(str(np.round(np.mean(pixel_aupro_list) * 100, decimals=1)))
            headers.append('pixel_aupro')
        table_ls.append(mean_row)
        results = tabulate(table_ls, headers=headers, tablefmt="pipe")
    elif args.metrics == 'image-pixel-level':
        # logger
        mean_row = ['mean', str(np.round(np.mean(pixel_auroc_list) * 100, decimals=1))]
        headers = ['objects', 'pixel_auroc']
        if compute_pixel_aupro and pixel_aupro_list:
            mean_row.append(str(np.round(np.mean(pixel_aupro_list) * 100, decimals=1)))
            headers.append('pixel_aupro')
        mean_row.extend([
            str(np.round(np.mean(image_auroc_list) * 100, decimals=1)),
            str(np.round(np.mean(image_ap_list) * 100, decimals=1))
        ])
        headers.extend(['image_auroc', 'image_ap'])
        table_ls.append(mean_row)
        results = tabulate(table_ls, headers=headers, tablefmt="pipe")
    logger.info("\n%s", results)

if __name__ == '__main__':
    parser = argparse.ArgumentParser("MRAD Testing", add_help=True)
    # 测试数据集指定类型
    parser.add_argument(
    "--category",
    type=str,
    nargs="+",
    default=None,
    help="Only evaluate specified categories"
    )
    # Paths ./data/MVTEC
    parser.add_argument("--data_path", type=str, default="/home/chen/research/datasets/processed/ZSAD/mvtec_anomaly_detection", help="path to test dataset")
    parser.add_argument("--save_path", type=str, default='./results/test_on_mvtec', help='path to save results')
    parser.add_argument("--checkpoint_path", type=str,
        default='./checkpoints/test_on_mvtec.pth', help='path to checkpoint')
    parser.add_argument("--cache_dir", type=str, default='./cache', help='directory for cache files')
    # Model parameters
    parser.add_argument("--dataset", type=str, default='mvtec')
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--depth", type=int, default=9, help="learnable_text_embedding_depth")
    parser.add_argument("--n_ctx", type=int, default=12, help="prompt length")
    parser.add_argument("--t_n_ctx", type=int, default=4, help="learnable_text_embedding_length")
    parser.add_argument("--feature_map_layer", type=int,  nargs="+", default=[0, 1, 2, 3], help="feature map layers")
    parser.add_argument("--metrics", type=str, default='image-pixel-level', help='metrics: image-level, pixel-level, image-pixel-level')
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--sigma", type=int, default=4, help="gaussian filter sigma")
    parser.add_argument("--k", type=float, default=0.7, help="fusion weight (0.5, 0.7, 0.8)")
    parser.add_argument("--device",type=str,default='cuda:1')
    parser.add_argument("--visulize_bool",type=bool,default=False)
    parser.add_argument("--compute_pixel_aupro", type=bool, default=True, help="compute pixel-level AUPRO metric in addition to AUROC")
    parser.add_argument("--model_type", type=str, default='mrad-clip',
        choices=['mrad-clip', 'mrad-ft', 'mrad-tf'],
        help='Model type: mrad-clip (full), mrad-ft (fine-tuned), mrad-tf (train-free)')
    parser.add_argument("--online", action="store_true", help="enable causal target memory for MRAD-CLIP")
    parser.add_argument("--online_config", help="JSON for legacy, correction (V2), exchange (V3) or recurrence (V4)")
    parser.add_argument("--source_cache", choices=["mvtec", "visa"],
                        help="override source cache for additional target datasets")
    parser.add_argument("--online_trace", action="store_true",
                        help="save per-image V3/V4 diagnostics in the output directory")
    parser.add_argument("--online_ablation", action="store_true",
                        help="paired diagnostics for the selected V2/V3/V4 configuration")
    parser.add_argument("--no_pixel_aupro", dest="compute_pixel_aupro", action="store_false",
                        help="skip expensive AUPRO for all variants")
    parser.add_argument("--online_keep_order", action="store_true",
                        help="preserve within-class metadata order instead of seeded shuffle")
    parser.add_argument("--clip_cache", help="CLIP download directory (online default: ~/.cache/clip)")
    args = parser.parse_args()
    if not args.online and (args.online_config or args.online_keep_order):
        parser.error("--online_config and --online_keep_order require --online")
    if args.online and not args.clip_cache:
        args.clip_cache = os.path.expanduser("~/.cache/clip")
    print(args)
    setup_seed(args.seed)
    test(args)
