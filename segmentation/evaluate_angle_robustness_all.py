import pickle, torch, numpy as np, os
from tqdm import tqdm
from PIL import Image
from mmengine import Config
from mmseg.apis import init_model
import model
from torchvision import transforms

cfg = Config.fromfile('configs/vssm/upernet_vssm_mavsd_all_lr1e4.py')
model = init_model(cfg, '../work_dirs/mavsd_all_lr1e4/iter_160000.pth', device='cuda:0')
model.eval()

data_root = '/home/carve/data'
target_size = (640, 640)
img_transform = transforms.Compose([
    transforms.Resize(target_size, interpolation=Image.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean=[123.675/255, 116.28/255, 103.53/255],
                         std=[58.395/255, 57.12/255, 57.375/255])
])

class_names = [
    'Background', 'Solidago canadensis', 'Person', 'Road', 'Pine',
    'Bush', 'Reed', 'Stone', 'Water', 'Cypress', 'Building',
    'Vegetable garden', 'Electric bicycle'
]
num_classes = len(class_names)

def evaluate_angle(angle):
    split_file = f'ImageSets/val_{angle}.txt'
    split_path = os.path.join(data_root, split_file)
    if not os.path.exists(split_path):
        img_dir = os.path.join(data_root, 'test', f'{angle}degree')
        if not os.path.exists(img_dir):
            return None
        files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])
        lines = [f'{angle}degree/{os.path.splitext(f)[0]}' for f in files]
        os.makedirs(os.path.dirname(split_path), exist_ok=True)
        with open(split_path, 'w') as f:
            f.write('\n'.join(lines))
    with open(split_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    img_paths = [os.path.join(data_root, 'test', f'{l}.png') for l in lines]
    gt_paths = [os.path.join(data_root, 'gt', f'{l}.png') for l in lines]

    results = []
    for img_path in tqdm(img_paths, desc=f'推理 {angle}°'):
        img = Image.open(img_path).convert('RGB')
        img_tensor = img_transform(img).unsqueeze(0).cuda()
        with torch.no_grad():
            seg_logit = model(img_tensor)
        seg_pred = seg_logit.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        results.append({'seg_pred': seg_pred})

    confusion = np.zeros((num_classes, num_classes), dtype=np.float64)
    for idx, gt_path in enumerate(gt_paths):
        gt = np.array(Image.open(gt_path), dtype=np.uint8)
        gt = np.array(Image.fromarray(gt).resize(target_size, Image.NEAREST))
        pred = results[idx]['seg_pred']
        if pred.shape != target_size[::-1]:
            pred = np.array(Image.fromarray(pred.astype(np.uint8)).resize(target_size, Image.NEAREST))
        mask = (gt != 255)
        gt = gt[mask]; pred = pred[mask]
        for true, p in zip(gt, pred):
            if true < num_classes and p < num_classes:
                confusion[true][p] += 1

    iou_per_class = []
    for cls_idx in range(num_classes):
        intersection = confusion[cls_idx, cls_idx]
        union = confusion[cls_idx, :].sum() + confusion[:, cls_idx].sum() - intersection
        iou = intersection / union if union > 0 else float('nan')
        iou_per_class.append(iou)
    mIoU = np.nanmean(iou_per_class)
    return iou_per_class, mIoU

angles = ['30', '45', '60', '90']
all_results = {}
print('\n========== all 模型角度鲁棒性分析 ==========\n')
for angle in angles:
    print(f'▶ 评估 {angle}° 测试集:')
    iou_list, miou = evaluate_angle(angle)
    if iou_list is None: continue
    all_results[angle] = (iou_list, miou)
    print(f'  mIoU: {miou*100:.2f}%')

# 打印表格
print('\n========== 汇总 ==========')
print(f'{"Class":<22s} {"30°":>6s} {"45°":>6s} {"60°":>6s} {"90°":>6s}')
print('-'*50)
for cls_idx, name in enumerate(class_names):
    row = f'{name:<22s} '
    for angle in angles:
        iou = all_results[angle][0][cls_idx]
        row += f'{iou*100:6.2f}' if not np.isnan(iou) else '  nan '
    print(row)
print('-'*50)
row = f'{"mIoU":<22s} '
for angle in angles:
    row += f'{all_results[angle][1]*100:6.2f}'
print(row)

with open('../work_dirs/mavsd_all_lr1e4/angle_robustness.txt', 'w') as f:
    f.write('all 模型角度鲁棒性分析\n')
    for angle in angles:
        iou_list, miou = all_results[angle]
        f.write(f'{angle}° mIoU: {miou*100:.2f}\n')
        for name, iou in zip(class_names, iou_list):
            iou_str = f'{iou*100:.2f}' if not np.isnan(iou) else 'nan'
            f.write(f'  {name} {iou_str}\n')
print('\n结果已保存')
