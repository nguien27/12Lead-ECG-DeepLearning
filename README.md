# Đồ Án Phân Loại Bệnh Tim Qua Tín Hiệu ECG 12 Chuyển Đạo

## Tổng quan / Overview

Dự án nghiên cứu và phát triển hệ thống phân loại bệnh tim tự động từ tín hiệu ECG 12 chuyển đạo sử dụng Deep Learning. Dự án đã trải qua nhiều giai đoạn thử nghiệm (Ablation Study) với kết quả tốt nhất đạt **0.9128** (SE-BiLSTM + 6 đặc trưng HRV + CV9).

**Dataset:** A Large Scale 12-lead Electrocardiogram Database for Arrhythmia Study (PhysioNet)

This project develops an automated cardiac disease classification system from 12-lead ECG signals using Deep Learning, achieving best accuracy of **0.9128** through extensive ablation studies.

---

## 🏆 Kiến trúc mô hình tốt nhất / Best Model Architecture

**SE-BiLSTM-6DACTRUNG_CV9** (Accuracy: 0.9128)

- **Multimodal Fusion**: Kết hợp tín hiệu ECG + 6 đặc trưng HRV (Heart Rate Variability)
- **SE-Block**: Squeeze-and-Excitation attention mechanism cho feature enhancement
- **BiLSTM**: Bidirectional LSTM để học temporal patterns
- **Lead-wise Dropout Augmentation**: Tăng cường dữ liệu theo từng chuyển đạo
- **Cross-Validation**: 9-fold CV để đảm bảo tính tổng quát
- **Parameters**: 303,678 params (1.16 MB)

---

## 📊 Các nhãn bệnh / Disease Labels

Hệ thống phân loại 6 loại bệnh tim phổ biến + 1 nhãn bình thường:

| SNOMED Code | Tên tiếng Việt | Tên tiếng Anh | Ký hiệu | Số lượng |
|-------------|----------------|---------------|---------|----------|
| 426783006 | Nhịp xoang bình thường | Sinus Rhythm | SR | 8,125 |
| 426177001 | Nhịp chậm xoang | Sinus Bradycardia | SB | 16,559 |
| 427084000 | Nhịp nhanh xoang | Sinus Tachycardia | ST | 7,255 |
| 164890007 | Cuồng nhĩ | Atrial Fibrillation | AF | 8,060 |
| 164934002 | Thay đổi sóng T | T-Wave Change | TWC | 7,043 |
| 427393009 | Loạn nhịp xoang | Sinus Arrhythmia | SA | 2,550 |

**Tổng số bản ghi**: 45,152 file ECG từ dataset PhysioNet

---

## 🔬 Đặc trưng HRV / HRV Features

### Nhóm Time-Domain (Miền thời gian)
1. **Mean RR**: Khoảng cách trung bình giữa các nhịp tim → Phát hiện ST/SB
2. **SDNN**: Độ lệch chuẩn của tất cả khoảng RR → Đo khả năng thích nghi tim
3. **RMSSD**: Căn bậc hai trung bình bình phương các hiệu khoảng RR → Phát hiện AF/SA

### Nhóm Geometric (Hình học - Poincare Plot)
4. **SD1**: Độ rộng elip (biến thiên ngắn hạn) → Hoạt động đối giao cảm
5. **SD2**: Độ dài elip (biến thiên dài hạn) → Cân bằng giao cảm/đối giao cảm
6. **SD Ratio**: Tỷ lệ SD1/SD2 → Nhận diện SA (khi ratio → 1)

---

## 📁 Cấu trúc thư mục / Directory Structure

```
UPGIT/
├── Scipt_Notebook/              # Các notebook thử nghiệm theo giai đoạn
│   ├── 1 DỮ LIỆU THÔ_0.7308.ipynb
│   ├── 2 BỘ LỌC NHIỄU (FILTERING)_0.7412.ipynb
│   ├── 3.1 NHÁNH Z-SCORE_75.ipynb
│   ├── 3.2 NHÁNH MIN-MAX-0.6139.ipynb
│   ├── 4.1 NHÁNH CLASS WEIGHT_0.7939.ipynb
│   ├── 4.2 NHÁNH FOCAL LOSS_0.7111.ipynb
│   ├── 5.2 MULTIMODAL 0.7825.ipynb
│   ├── 6.2 multimodal-threshold_0.8367.ipynb
│   ├── 7.1 multimodol_(SE-Block)-0.85.ipynb
│   ├── 7.2 multimodol-trans-0-8436.ipynb
│   ├── 8.1 multimodol_(SE-Block)-Aug-0.8472.ipynb
│   ├── 9.1 multimodol_(SE-Block)-bi-lstm_0.8829.ipynb
│   ├── 10.1 multimodol_(SE-Block)_BiLSTM_3đthh_0.8921.ipynb
│   ├── 10.2 attention-based-fusion_cv5_9050.ipynb
│   ├── 11 multimodol-se-block-bilstm3-thh-cv9-0-9128.ipynb ⭐ BEST
│   └── 12.1 Trans_6_nhan_0.8941.ipynb
├── SOTA/                        # State-of-the-art models
│   ├── 00_ecg-hybird2-0-8962.ipynb (Hybrid CNN-Transformer)
│   ├── 01_ecg-hybird2-12nhan_0.6313.ipynb
│   └── 02_ecg-hybird2-12nhan-0.6390.ipynb
├── tlieu/                       # Tài liệu tham khảo
│   ├── ECG_Signal_Classification_Using_Interpretable_KAN_.pdf
│   ├── A Novel Non-Gaussian Feature Normalization Method.pdf
│   ├── algorithms-18-00090.pdf
│   └── The ECG Made easy book.pdf
├── thong_ke_nhan_ECG.ipynb      # Thống kê dataset PhysioNet
├── Ablation_Study_old.md        # Sơ đồ ablation study chi tiết
├── README.md
├── requirements.txt
└── environment.yml
```

---

## 🛠️ Yêu cầu hệ thống / System Requirements

- **Python**: 3.10+
- **TensorFlow**: 2.19.0+ (hoặc PyTorch 2.0+)
- **CUDA**: 11.8+ (cho GPU training)
- **RAM**: 16GB+ khuyến nghị
- **GPU**: NVIDIA GPU với 8GB+ VRAM (khuyến nghị)
- **Disk**: 50GB+ (cho dataset PhysioNet ~10GB)

---

## 📦 Cài đặt / Installation

### 1. Clone repository

```bash
git clone <repository-url>
cd UPGIT
```

### 2. Tải dataset PhysioNet

```bash
# Option 1: Tải trực tiếp từ PhysioNet
wget -r -N -c -np https://physionet.org/files/ecg-arrhythmia/1.0.0/

# Option 2: Sử dụng Kaggle (nếu có tài khoản)
kaggle datasets download -d nguyenhongnguien/1212121212
unzip 1212121212.zip
```

### 3. Tạo môi trường ảo

```bash
# Sử dụng conda (khuyến nghị)
conda env create -f environment.yml
conda activate ecg-classification

# Hoặc sử dụng venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

### 4. Cài đặt dependencies bổ sung

```bash
# Thư viện đặc biệt cho ECG
pip install wfdb scipy pywavelets

# Multi-label stratification
pip install iterative-stratification

# Optional: Weights & Biases cho tracking
pip install wandb
```

---

## 🚀 Sử dụng / Usage

### Training từ đầu

```python
# Mở notebook tốt nhất
jupyter notebook "Scipt_Notebook/11-multimodol-se-block-bilstm3-thh-cv9-0-9128.ipynb"

# Hoặc chạy từ terminal
python train.py --model se_bilstm --features hrv --cv_folds 9
```

### Inference

```python
from model import load_model
from preprocessing import preprocess_ecg

# Load model
model = load_model('models/se_bilstm_cv9_best.h5')

# Đọc file ECG
signal = wfdb.rdsamp('path/to/ecg_file')

# Tiền xử lý
processed = preprocess_ecg(signal, mode='Z-SCORE')

# Dự đoán
predictions = model.predict(processed)
```

---

## 📈 Kết quả Ablation Study / Results

### Giai đoạn 1: Baseline
| Phương pháp | Accuracy | Ghi chú |
|-------------|----------|---------|
| Raw Data | 0.7308 | Không xử lý |
| Filtering (Notch + Bandpass) | 0.7412 | +1.04% |

### Giai đoạn 2: Normalization
| Phương pháp | Accuracy | Ghi chú |
|-------------|----------|---------|
| Z-Score | 0.7500 | Tốt hơn Min-Max |
| Min-Max | 0.6139 | Không phù hợp |

### Giai đoạn 3: Class Imbalance
| Phương pháp | Accuracy | Ghi chú |
|-------------|----------|---------|
| Class Weight | 0.7939 | Tốt nhất giai đoạn này |
| Focal Loss | 0.7111 | Kém hơn |

### Giai đoạn 4: Multimodal
| Phương pháp | Accuracy | Ghi chú |
|-------------|----------|---------|
| Multimodal (ECG + 3 HRV) | 0.7825 | Baseline multimodal |
| + Threshold Tuning | 0.8367 | +5.42% |

### Giai đoạn 5: Attention Mechanisms
| Phương pháp | Accuracy | Ghi chú |
|-------------|----------|---------|
| + SE-Block | 0.8536 | +1.69% |
| + Transformer | 0.8436 | Kém hơn SE-Block |

### Giai đoạn 6: Data Augmentation
| Phương pháp | Accuracy | Ghi chú |
|-------------|----------|---------|
| + Lead-wise Dropout | 0.8472 | Tốt nhất |
| + Random Time Shift + Noise | 0.8125 | Kém hơn |

### Giai đoạn 7: Temporal Modeling
| Phương pháp | Accuracy | Ghi chú |
|-------------|----------|---------|
| + BiLSTM | 0.8835 | +3.63% |
| + BiLSTM + Aug | 0.8829 | Tương đương |

### Giai đoạn 8: HRV Features
| Phương pháp | Accuracy | Ghi chú |
|-------------|----------|---------|
| + 3 HRV Features | 0.8921 | +0.86% |
| + Attention Fusion (CV5) | 0.9050 | +1.29% |
| + 6 HRV Features (CV9) | **0.9128** | ⭐ BEST +0.78% |

### SOTA Models
| Model | Accuracy | Params | Ghi chú |
|-------|----------|--------|---------|
| Hybrid2 (CNN-Transformer) | 0.8962 | 338K | Phức tạp hơn |
| Transformer 6-head | 0.8941 | - | Tốt cho 6 nhãn |

---

## 🔧 Kỹ thuật xử lý dữ liệu / Data Processing Pipeline

### 1. Filtering (Lọc nhiễu)
```python
# Notch Filter: Loại bỏ nhiễu điện lưới 50Hz
signal = notch_filter(signal, cutoff=50.0, fs=500.0, q=30.0)

# Bandpass Filter: Giữ lại tần số 0.5-45Hz
signal = butter_bandpass_filter(signal, lowcut=0.5, highcut=45.0, fs=500)
```

### 2. Normalization
```python
# Z-Score (Khuyến nghị)
mean = np.mean(signal, axis=1, keepdims=True)
std = np.std(signal, axis=1, keepdims=True)
signal = (signal - mean) / (std + 1e-7)
```

### 3. Augmentation
```python
# Lead-wise Dropout: Ngẫu nhiên loại bỏ 1-2 chuyển đạo
signal = lead_wise_dropout(signal, drop_prob=0.2)
```

### 4. HRV Feature Extraction
```python
# Trích xuất 6 đặc trưng HRV từ tín hiệu ECG
hrv_features = extract_hrv_features(signal)
# Output: [Mean_RR, SDNN, RMSSD, SD1, SD2, SD_Ratio]
```

---

## 📊 Metadata Processing

### Smart Age Imputation
```python
# Điền tuổi thiếu bằng median theo từng nhóm bệnh
median_dict = {
    'Nhip_Xoang_BT': 52.0,
    'Nhip_Cham_Xoang': 56.0,
    'Nhip_Nhanh_Xoang': 43.0,
    'Cuong_Nhi': 72.0,
    'Thay_Doi_Song_T': 64.0,
    'Loan_Nhip_Xoang': 25.0
}
```

### Feature Engineering
```python
# Chuẩn hóa tuổi (Z-score)
age_norm = (age - age_mean) / (age_std + 1e-7)

# Mã hóa giới tính
sex_male = 1 if sex == 'Male' else 0
```

---

## 🎯 Hyperparameters (Best Model)

```python
# Model Architecture
SE_BLOCK_RATIO = 16
BILSTM_UNITS = 128
BILSTM_LAYERS = 3
DROPOUT_RATE = 0.3

# Training
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
OPTIMIZER = 'Adam'

# Cross-Validation
CV_FOLDS = 9
STRATIFIED = True  # Multi-label stratification

# Augmentation
LEAD_DROPOUT_PROB = 0.2
```

---

## 📚 Tài liệu tham khảo / References

1. **ECG Signal Classification Using Interpretable KAN** (tlieu/)
2. **A Novel Non-Gaussian Feature Normalization Method** (tlieu/)
3. **Algorithms for ECG Analysis** (algorithms-18-00090.pdf)
4. **The ECG Made Easy Book** (tlieu/)
5. **PhysioNet Dataset**: https://physionet.org/content/ecg-arrhythmia/1.0.0/

---

## 🤝 Đóng góp / Contributing

Vui lòng tạo pull request hoặc mở issue để đóng góp vào dự án.

---

## 📝 License

[Specify your license here]

---

## 👥 Liên hệ / Contact

[Your contact information]

---

## 🙏 Acknowledgments

- PhysioNet for providing the ECG dataset
- TensorFlow/Keras team
- All contributors and researchers in the field
