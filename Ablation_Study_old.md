                                                                      [ DỮ LIỆU THÔ (RAW DATA) ] - 0.73----------------------------------------\
                                                                          (File .mat - 12 Chuyển đạo)                                           |
                                                                                      |                                                         |
                                                                                      v                                                         |
                                                                    [ BỘ LỌC NHIỄU (FILTERING) ] - 0.74                                         |
                                                                    --------------------------------------                                      |
                                                                    |  1. Notch Filter (Khử nhiễu 50Hz)  |                                      |
                                                                    |  2. Bandpass (0.5Hz - 45Hz)        |                                      |
                                                                    --------------------------------------                                      |
                                                                                      |                                                         |
                                                                        ______________|______________                                           |
                                                                        |                            |                                          | threshold > 0.5
                                                                        v                            v                                          |
                                                                [ NHÁNH Z-SCORE ]           [ NHÁNH MIN-MAX ]                                   |
                                                        (Công thức: z = (x - μ) / σ)    (Công thức:x' = (x-min)/(max-min))                      |
                                                                       0.75                         0.61                                        |
                                                                        |                                                                       |
                                 _______________________________________|_________________________________________                              |
                                |                                       |                                         |                             |
                                |                                       |                                         |                             |
                     [ NHÁNH CLASS WEIGHT ]                     [ NHÁNH FOCAL LOSS ]                 [ NHÁNH WEIGHT(NO_Metadata) ]              |
                            0.7939                                    0.7111                                   0.7758                           |
                                |                                       |                                                                       |
              __________________|___________________                    |                                                                       |
              |                 |                  |                    |                                                                       |
       [ CHIA ĐỂ TRỊ ]          |            [ MULTIMODAL ]             |                                                                       |
     (Train qua 3 model)        |  (Kết hợp ECG + HRV(3 Đặc trưng HPV)) |                                                                       |
           0.5865               |               0.7825                  |----------------------------------------------------------------------/
                                |                  |                    |
                               -|------------------|--------------------|-
                                |         [ TUNING THRESHOLD ]          |
                               -|---------------------------------------|-
                                |                  |                    |
                                |                  |                    |
                         [ CLASS WEIGHT ]    [ MULTIMODAL ]        [ FOCAL LOSS ]
                            0.8032              0.8367                 0.8109
                                                  |---------------------------------------------------------------------------------------------
          ________________________________________|________________________________________
         |                                        |                                       |
         |                                        |                                       |
[+ Attention (SE-Block)]                    [ + Transformer]                 [ + Attention (SE-Block) + Aug ]
       0.8536                                   0.8436                  (Random Time Shift + Gaussian Noise) - 0.8125
         |
         |
         |_________________________________________________________________________________
         |                                        |                                       |                                                                       
         |                                        |                                       |                                                            
      [+ Aug]                                 [ + Aug ]                                   |                                                             
 (LEAD-WISE-DROPOUT)               (Random Time Shift + Gaussian Noise)                   |                                                           
       0.8472                                  0.8125                                  (No_Aug)
         |                                                                                |
         |                                                                                |
         |                                                                                |
   [ + BI-LSTM ]                                                                    [ + BI-LSTM ]  
      0.8829                                                                            0.8835
                                                                                          |
                                                             _____________________________|______________________________
                                                             |                                                          |
                                                             |                                                          |
                                                    [+3 Đặc trưng Hình học]                                [ attention-based-fusion_cv5 ] 
                                            (Sử dụng phương pháp Simple Concatenation)                  (Sử dụng cơ chế Attention-based Fusion)
                                                          0.8921                                                      0.9050
                                                             |                                              Total params: 338,718 (1.29 MB)
                                                             |
                                                        [ + CV 9]
                                                          0.9128 
                      ---------------------------"SE-Bi-LSTM-6DACTRUNG_CV9"----------------|--------------------15 nhãn (classweight)
                      |                       Total params: 303,678 (1.16 MB)              |                           0.6773      
                      |                                      |                             |                                     
                      |                                      |                             |                            
                      |                                      |             -------------------------------                
                  (8 nhãn)                               (7 nhãn)         | SE Block → Lead-wise Attention |
                   0.8775                                 0.8199          | BiLSTM→Transformer 6&7&15 Nhãn |
                                                            |               --------------------------------
                                                            |                  0.8941 & 0.8138 & 0.6702
                                                         Focalloss                        |  
                                                          0.8306                          |
                                                                                          |
                                                                                          |
                                                                                          |
                                                           -------------------------------|------------------------------
                                                           |                              |                             |
                                                           |                              |                             |
                                                    6 nhãn (update)            7 nhãn (hybird2_CV_7)                7 nhãn (hybird1)        
                                                       0.8924                           0.8150                          0.8424
                                                                                          |
                                                                                          |-----------------------------
                                                                                          |                             |
                                                                              [Phương pháp train 3 Phase]        8 nhãn (hybird2_CV_7)
                                                                                          |                            0.8610
                                                                                          |
                                                                     ---------------------|---------------------
                                                                     |                                         |
                                                                     |                                         |
                                                                  7 nhãn                                     8 nhãn         
                                                                  0.8126                                     0.8699































target_map (hiện tại) = {
    '426783006': 'Nhip_Xoang_BT(SR)',
    '426177001': 'Nhip_Cham_Xoang(SB)',
    '427084000': 'Nhip_Nhanh_Xoang(ST)',
    '164890007': 'Cuong_Nhi(AF)',
    '164934002': 'Thay_Doi_Song_T(TWC)',
    '427393009': 'Loan_Nhip_Xoang(SA)'
}                     

1. Nhóm Đặc trưng Miền thời gian (Time-Domain Features)

01: Mean RR (Trung bình RR),Ý nghĩa: Khoảng cách trung bình giữa các nhịp tim (tính bằng giây).
Tác dụng: Giúp Model nhận diện ngay lập tức Nhịp nhanh xoang (ST) khi Mean RR thấp hoặc Nhịp chậm xoang (SB) khi Mean RR cao.

02: SDNN (Standard Deviation),Ý nghĩa: Độ lệch chuẩn của tất cả các khoảng RR.
Tác dụng: Đo lường khả năng thích nghi tổng thể của hệ thần kinh thực vật. SDNN quá thấp thường liên quan đến tình trạng suy tim hoặc căng thẳng cực độ.

03: RMSSD (Root Mean Square),"Ý nghĩa: Căn bậc hai trung bình bình phương các hiệu khoảng RR kế tiếp.
Tác dụng: Chỉ số ""vàng"" để phát hiện Cuồng nhĩ hoặc Loạn nhịp xoang. RMSSD cực cao cho thấy nhịp tim biến đổi hỗn loạn, không theo chu kỳ."

2. Nhóm Đặc trưng Hình học (Non-linear / Poincare Plot)

04: SD1 (Độ rộng Elip),Ý nghĩa: Đo lường sự biến thiên ngắn hạn (tức thời) giữa các nhịp kế tiếp.
Tác dụng: Phản ánh hoạt động của hệ đối giao cảm. SD1 cao đột biến là dấu hiệu của các cơn loạn nhịp kịch phát.

05: SD2 (Độ dài Elip),Ý nghĩa: Đo lường sự biến thiên dài hạn của toàn bộ bản ghi ECG.
Tác dụng: Phản ánh sự cân bằng giữa hệ giao cảm và đối giao cảm. Giúp Model phân biệt người có trái tim khỏe mạnh (SD2 > SD1) với người bị bệnh lý nền.

06: SD Ratio (SD1 / SD2),"Ý nghĩa: Tỷ lệ giữa biến thiên ngắn hạn và dài hạn.
Tác dụng: Chỉ số quan trọng để nhận diện Loạn nhịp xoang (SA). Khi tỷ lệ này tiến gần về 1 (hình đám mây tròn), đó là dấu hiệu của sự mất kiểm soát nhịp điệu sinh học."