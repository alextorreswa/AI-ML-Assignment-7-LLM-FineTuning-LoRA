# 📘 AI-ML-Assignment-7 — Fine-Tuning a Language Model with LoRA (PEFT)

**Author:** Alex Torres  
**Course:** AD331 – Artificial Intelligence / Machine Learning  
**Assignment:** Transfer Learning + Parameter-Efficient Fine-Tuning  
**Base Model:** `distilbert-base-uncased`  
**Dataset:** IMDb Movie Reviews (Hugging Face Datasets)

---

## 📌 Project Overview

This project demonstrates **Transfer Learning** by fine-tuning a pre-trained transformer model using **Parameter-Efficient Fine-Tuning (PEFT)**, specifically **LoRA (Low-Rank Adaptation)**.

The task is **sentiment classification**: predicting whether a movie review is *positive* or *negative*.  
Using LoRA makes model adaptation significantly faster, lighter, and more resource-efficient.

---

## 🧠 Model + Dataset

### **Base Model**
- `distilbert-base-uncased`
- 6-layer version of BERT with ~66M parameters
- Lightweight and optimized for downstream text tasks

### **Dataset**
- IMDb Movie Reviews (`imdb`)
- 50,000 labeled reviews
- Classes: `0 = negative`, `1 = positive`

A small subset (≈4,000 train / 1,000 validation / 1,000 test) was used for faster training.

---

## ⚙️ LoRA Configuration

| Parameter | Value | Description |
|----------|--------|-------------|
| `lora_r` | 8 | Low-rank dimension for adapter matrices |
| `lora_alpha` | 16 | Scaling factor controlling update magnitude |
| `lora_dropout` | 0.05 | Dropout applied to LoRA layers |
| `target_modules` | `["q_lin", "v_lin"]` | Apply LoRA to DistilBERT attention projections |
| `task_type` | `SEQ_CLS` | Sequence classification |

LoRA replaces full-weight updates with small low-rank adapters injected into the model's attention layers.

---

## 📝 Final Evaluation Metrics

Replace the placeholder values after running training:

### **Test Set Performance**
| Metric | Value |
|--------|--------|
| **Accuracy** | `0.889` |
| **F1-Score** | `0.8919` |

### **Baseline (Majority Class)**
| Metric | Value |
|--------|--------|
| **Baseline Accuracy** | `0.5120` |

---

## 🚀 Why LoRA Saves Computational Resources

Traditional fine-tuning updates **all** model weights — millions of parameters.

**LoRA**, instead:

- **Freezes** the original model weights  
- Injects **tiny trainable matrices** (`A` and `B`)  
- Only trains these **low-rank adapters**

This reduces:

- **Trainable parameters** (down to <1% of full model)  
- **Memory usage**  
- **VRAM consumption**  
- **Training time**

And still achieves high performance because the original pretrained knowledge remains intact.
