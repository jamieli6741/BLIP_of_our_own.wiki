
# 在自定义数据集上微调BLIP模型

## 1. 数据集准备

### 数据集格式

BLIP VQA需要以下格式的数据：

```json
[
  {
    "image": "path/to/image1.jpg",
    "question": "What color is the car?",
    "answer": "The car is red.",
    "question_id": 1
  },
  {
    "image": "path/to/image2.jpg", 
    "question": "How many people are there?",
    "answer": "There are three people.",
    "question_id": 2
  }
]
```

### 数据集准备脚本

```python
# prepare_custom_dataset.py
import json
import os
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split

class CustomDatasetPreparer:
    def __init__(self, data_dir, output_dir):
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def prepare_vqa_dataset(self, annotations_file):
        """
        准备VQA格式的数据集
        annotations_file: CSV或JSON文件，包含image_path, question, answer
        """
        # 读取标注
        if annotations_file.endswith('.csv'):
            df = pd.read_csv(annotations_file)
        else:
            df = pd.read_json(annotations_file)
        
        # 构建VQA格式
        vqa_data = []
        for idx, row in df.iterrows():
            # 验证图片存在
            img_path = os.path.join(self.data_dir, row['image_path'])
            if os.path.exists(img_path):
                vqa_data.append({
                    'image': img_path,
                    'question': row['question'],
                    'answer': row['answer'],
                    'question_id': idx
                })
        
        # 分割训练/验证/测试集
        train_data, temp_data = train_test_split(vqa_data, test_size=0.3, random_state=42)
        val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)
        
        # 保存数据集
        with open(f'{self.output_dir}/train.json', 'w') as f:
            json.dump(train_data, f, indent=2)
        
        with open(f'{self.output_dir}/val.json', 'w') as f:
            json.dump(val_data, f, indent=2)
            
        with open(f'{self.output_dir}/test.json', 'w') as f:
            json.dump(test_data, f, indent=2)
        
        print(f"Dataset prepared:")
        print(f"Train: {len(train_data)} samples")
        print(f"Val: {len(val_data)} samples")
        print(f"Test: {len(test_data)} samples")
        
        return train_data, val_data, test_data

# 使用示例
preparer = CustomDatasetPreparer('data/images', 'data/processed')
preparer.prepare_vqa_dataset('data/annotations.csv')
```

## 2. 自定义数据集类

```python
# custom_dataset.py
import torch
from torch.utils.data import Dataset
from PIL import Image
import json
from transformers import BlipProcessor

class CustomVQADataset(Dataset):
    def __init__(self, json_path, processor, max_length=512):
        """
        自定义VQA数据集类
        
        Args:
            json_path: 数据集JSON文件路径
            processor: BLIP processor
            max_length: 最大序列长度
        """
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        
        self.processor = processor
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 加载并预处理图像
        image = Image.open(item['image']).convert('RGB')
        
        # 处理问题和图像
        encoding = self.processor(
            images=image,
            text=item['question'],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 处理答案（用于训练）
        answer_encoding = self.processor.tokenizer(
            item['answer'],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 准备返回的字典
        return_dict = {
            'pixel_values': encoding['pixel_values'].squeeze(),
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': answer_encoding['input_ids'].squeeze()
        }
        
        return return_dict

# 数据增强版本
class AugmentedVQADataset(CustomVQADataset):
    def __init__(self, json_path, processor, max_length=512, augment=True):
        super().__init__(json_path, processor, max_length)
        self.augment = augment
        
        # 定义图像增强
        if augment:
            from torchvision import transforms
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomResizedCrop(size=(384, 384), scale=(0.8, 1.0)),
            ])
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 加载图像
        image = Image.open(item['image']).convert('RGB')
        
        # 应用数据增强
        if self.augment and self.transform:
            image = self.transform(image)
        
        # 继续原有处理流程...
        return super().__getitem__(idx)
```

## 3. 微调脚本

```python
# finetune_blip_vqa.py
import torch
from torch.utils.data import DataLoader
from transformers import (
    BlipProcessor, 
    BlipForQuestionAnswering,
    TrainingArguments,
    Trainer,
    get_linear_schedule_with_warmup
)
import numpy as np
from custom_dataset import CustomVQADataset
import evaluate
import os

class BLIPVQAFineTuner:
    def __init__(self, model_name="Salesforce/blip-vqa-base", output_dir="./finetuned_blip"):
        self.model_name = model_name
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载模型和处理器
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForQuestionAnswering.from_pretrained(model_name)
        self.model.to(self.device)
        
    def compute_metrics(self, eval_pred):
        """计算评估指标"""
        predictions, labels = eval_pred
        
        # 解码预测和标签
        decoded_preds = self.processor.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = self.processor.batch_decode(labels, skip_special_tokens=True)
        
        # 计算BLEU分数
        bleu = evaluate.load("bleu")
        bleu_result = bleu.compute(predictions=decoded_preds, references=decoded_labels)
        
        # 计算精确匹配
        exact_match = np.mean([pred.strip() == label.strip() 
                              for pred, label in zip(decoded_preds, decoded_labels)])
        
        return {
            'bleu': bleu_result['bleu'],
            'exact_match': exact_match
        }
    
    def train(self, train_dataset, val_dataset, training_config=None):
        """
        微调模型
        
        Args:
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            training_config: 训练配置字典
        """
        # 默认训练配置
        default_config = {
            'num_train_epochs': 5,
            'per_device_train_batch_size': 8,
            'per_device_eval_batch_size': 8,
            'warmup_steps': 500,
            'weight_decay': 0.01,
            'learning_rate': 5e-5,
            'gradient_accumulation_steps': 4,
            'fp16': torch.cuda.is_available(),
            'evaluation_strategy': 'epoch',
            'save_strategy': 'epoch',
            'logging_steps': 100,
            'save_total_limit': 3,
            'load_best_model_at_end': True,
            'metric_for_best_model': 'bleu',
            'greater_is_better': True,
        }
        
        # 更新配置
        if training_config:
            default_config.update(training_config)
        
        # 创建训练参数
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            **default_config
        )
        
        # 创建Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.processor.tokenizer,
            compute_metrics=self.compute_metrics,
        )
        
        # 开始训练
        print("Starting training...")
        trainer.train()
        
        # 保存最佳模型
        print("Saving model...")
        trainer.save_model(self.output_dir)
        self.processor.save_pretrained(self.output_dir)
        
        return trainer

# 主训练函数
def main():
    # 配置
    config = {
        'model_name': 'Salesforce/blip-vqa-base',
        'output_dir': './my_finetuned_blip',
        'train_data': 'data/processed/train.json',
        'val_data': 'data/processed/val.json',
        'num_epochs': 10,
        'batch_size': 4,
        'learning_rate': 3e-5,
    }
    
    # 初始化微调器
    finetuner = BLIPVQAFineTuner(
        model_name=config['model_name'],
        output_dir=config['output_dir']
    )
    
    # 准备数据集
    train_dataset = CustomVQADataset(
        config['train_data'], 
        finetuner.processor
    )
    
    val_dataset = CustomVQADataset(
        config['val_data'], 
        finetuner.processor
    )
    
    # 训练配置
    training_config = {
        'num_train_epochs': config['num_epochs'],
        'per_device_train_batch_size': config['batch_size'],
        'per_device_eval_batch_size': config['batch_size'],
        'learning_rate': config['learning_rate'],
    }
    
    # 开始训练
    trainer = finetuner.train(
        train_dataset,
        val_dataset,
        training_config
    )
    
    print("Training completed!")

if __name__ == "__main__":
    main()
```

## 4. 高级训练技巧

### 4.1 参数高效微调 (LoRA)

```python
# lora_finetune.py
from peft import LoraConfig, get_peft_model, TaskType

def apply_lora(model, r=16, lora_alpha=32, lora_dropout=0.1):
    """
    应用LoRA进行参数高效微调
    """
    # LoRA配置
    peft_config = LoraConfig(
        task_type=TaskType.QUESTION_ANS,
        inference_mode=False,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]  # 针对注意力层
    )
    
    # 获取PEFT模型
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    return model

# 在训练前应用
model = apply_lora(finetuner.model)
```

### 4.2 混合精度训练

```python
# 在训练配置中启用
training_config = {
    'fp16': True,  # 或 'bf16': True 如果硬件支持
    'gradient_checkpointing': True,  # 节省内存
}
```

### 4.3 数据并行训练

```python
# distributed_train.py
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def setup_distributed():
    """设置分布式训练"""
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))

# 在训练脚本中使用
# torchrun --nproc_per_node=4 distributed_train.py
```

## 5. 推理和评估

```python
# inference.py
from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

class BLIPInference:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = BlipProcessor.from_pretrained(model_path)
        self.model = BlipForQuestionAnswering.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
    
    def answer_question(self, image_path, question):
        """对单张图片进行问答"""
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        
        # 处理输入
        inputs = self.processor(image, question, return_tensors="pt").to(self.device)
        
        # 生成答案
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_length=50)
        
        # 解码答案
        answer = self.processor.decode(outputs[0], skip_special_tokens=True)
        
        return answer
    
    def batch_inference(self, image_paths, questions):
        """批量推理"""
        answers = []
        for img_path, question in zip(image_paths, questions):
            answer = self.answer_question(img_path, question)
            answers.append(answer)
        return answers

# 使用示例
inferencer = BLIPInference('./my_finetuned_blip')
answer = inferencer.answer_question('test_image.jpg', 'What is in the image?')
print(f"Answer: {answer}")
```

## 6. 完整的训练流程脚本

```bash
#!/bin/bash
# train.sh

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 准备数据
echo "Preparing dataset..."
python prepare_custom_dataset.py \
    --data_dir ./data/images \
    --annotations ./data/annotations.csv \
    --output_dir ./data/processed

# 微调模型
echo "Starting fine-tuning..."
python finetune_blip_vqa.py \
    --model_name Salesforce/blip-vqa-base \
    --output_dir ./finetuned_model \
    --train_data ./data/processed/train.json \
    --val_data ./data/processed/val.json \
    --num_epochs 10 \
    --batch_size 8 \
    --learning_rate 5e-5

# 评估模型
echo "Evaluating model..."
python evaluate_model.py \
    --model_path ./finetuned_model \
    --test_data ./data/processed/test.json

echo "Training completed!"
```

## 7. 常见问题和优化建议

### 内存优化
```python
# 1. 梯度累积
gradient_accumulation_steps = 8  # 有效批量大小 = batch_size * gradient_accumulation_steps

# 2. 梯度检查点
model.gradient_checkpointing_enable()

# 3. 优化器状态分片
from fairscale.optim import OSS
optimizer = OSS(params=model.parameters(), optim=torch.optim.AdamW, lr=5e-5)
```

### 数据集优化
```python
# 1. 数据预处理缓存
from datasets import Dataset
dataset = Dataset.from_json('train.json')
dataset = dataset.map(preprocess_function, batched=True, num_proc=4)
dataset.save_to_disk('./cached_dataset')

# 2. 动态批处理
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

data_collator = DataCollatorWithPadding(tokenizer=processor.tokenizer)
dataloader = DataLoader(dataset, batch_size=8, collate_fn=data_collator)
```

### 训练监控
```python
# 使用Weights & Biases
import wandb

wandb.init(project="blip-finetune", config=training_config)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    callbacks=[WandbCallback()]
)
```

## 总结

微调BLIP的关键步骤：
1. 准备符合格式的数据集
2. 创建自定义数据集类
3. 配置训练参数
4. 执行微调
5. 评估和部署

记住根据你的具体任务和数据集特点调整超参数！