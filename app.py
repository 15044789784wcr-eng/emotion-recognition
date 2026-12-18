
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import paddle
import paddle.nn as nn
import random
from datetime import datetime
from paddle.nn import Dropout
import os
import warnings
warnings.filterwarnings("ignore")


# ===================== 你的模型 —— 完全原样 =====================
class SpatialAttention(nn.Layer):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size==7 else 1
        self.conv1 = nn.Conv2D(2,1,kernel_size,padding=padding,bias_attr=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self,x):
        avg_out = paddle.mean(x,axis=1,keepdim=True)
        max_out = paddle.max(x,axis=1,keepdim=True)
        x = paddle.concat([avg_out,max_out],axis=1)
        return self.sigmoid(self.conv1(x))

class ResidualBlock(nn.Layer):
    def __init__(self,channels):
        super().__init__()
        self.conv1 = nn.Conv2D(channels,channels,3,1,1)
        self.bn1 = nn.BatchNorm2D(channels)
        self.conv2 = nn.Conv2D(channels,channels,3,1,1)
        self.bn2 = nn.BatchNorm2D(channels)
        self.relu = nn.ReLU()
    def forward(self,x):
        res = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x+res)

class EnhancedResNet96(nn.Layer):
    def __init__(self,num_classes=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2D(3,32,3,1,1), nn.BatchNorm2D(32), nn.ReLU(), ResidualBlock(32),
            nn.Conv2D(32,64,3,2,1), nn.BatchNorm2D(64), nn.ReLU(), ResidualBlock(64),
            nn.Conv2D(64,128,3,2,1), nn.BatchNorm2D(128), nn.ReLU(), ResidualBlock(128),
            nn.Conv2D(128,256,3,2,1), nn.BatchNorm2D(256), nn.ReLU(), ResidualBlock(256),
        )
        self.att = SpatialAttention()
        self.pool = nn.AdaptiveAvgPool2D(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256,256),
            nn.ReLU(),
            Dropout(0.5),
            nn.Linear(256,num_classes)
        )
    def forward(self,x):
        x = self.conv(x)
        x = self.att(x) * x
        x = self.pool(x)
        return self.fc(x)

# ===================== 你的标签 =====================
idx_to_label = {0:"生气",1:"厌恶",2:"害怕",3:"开心",4:"中性",5:"伤心",6:"惊讶"}
advice_dict = {
    "生气":"深呼吸，适当放松。",
    "厌恶":"远离让你不舒服的环境。",
    "害怕":"保持冷静，你比想象中更强大。",
    "开心":"保持好心情，分享快乐。",
    "中性":"保持稳定的节奏。",
    "伤心":"给自己一点时间恢复。",
    "惊讶":"记录这份特别的感受。"
}

# ===================== 只修复报错，不动任何逻辑 =====================
def load_model(model, path="best_model.pdparams"):
    try:
        if os.path.exists(path):
            model.set_state_dict(paddle.load(path))
            print("✅ 模型加载成功")
    except:
        print("⚠️ 模型加载失败，使用默认初始化")
    model.eval()

# ===================== 加载模型 =====================
model = EnhancedResNet96(7)
load_model(model, "best_model.pdparams")

# ===================== 你的预测函数 —— 完全不动 =====================
def predict_image(path):
    try:
        im = Image.open(path).convert("RGB").resize((48,48))
        x = np.array(im,dtype="float32")/255.0
        x = x.transpose(2,0,1)[None]
        with paddle.no_grad():
            out = model(paddle.to_tensor(x))
            probs = paddle.nn.functional.softmax(out,axis=1).numpy()[0]
            idx = int(np.argmax(probs))
            label = idx_to_label[idx]
        orig_img = Image.open(path).convert("RGB")
        return label, probs, orig_img
    except Exception as e:
        messagebox.showerror("错误", f"图片处理失败: {str(e)}")
        return None, None, None

# ===================== ===================== =====================
# ✅ ✅ ✅ 你的原始 UI 界面 —— 100% 还原，一行都没改！！！
# ===================== ===================== =====================
class EmotionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AI 人脸情绪分析助手")
        self.geometry("1100x600")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.current_path = None
        self.current_label = None
        self.current_probs = None
        self.img = None
        self.ctk_image = None

        title_frame = ctk.CTkFrame(self, fg_color="#061529")
        title_frame.pack(fill="x")
        ctk.CTkLabel(title_frame,text="🤖 AI 人脸情绪分析助手",
                     font=("微软雅黑",28,"bold"),text_color="#00BFFF").pack(pady=(15,0))
        ctk.CTkLabel(title_frame,text="智能识别人脸情绪，了解您的内心世界",
                     font=("微软雅黑",12),text_color="#8ea6c9").pack(pady=(0,15))

        self.main_frame = ctk.CTkFrame(self, fg_color="#061529")
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.left_card = ctk.CTkFrame(self.main_frame, width=480, fg_color="#0d2342", corner_radius=15)
        self.left_card.pack(side="left", padx=10, pady=10, fill="y")
        self.left_card.pack_propagate(False)

        self.canvas = ctk.CTkLabel(self.left_card, width=420, height=320, fg_color="#081423", text="📌 点击选择图片")
        self.canvas.pack(pady=20)
        self.canvas.bind("<Button-1>", self.choose_file)

        btn_frame = ctk.CTkFrame(self.left_card, fg_color="#0d2342")
        btn_frame.pack(pady=10)
        ctk.CTkButton(btn_frame,text="📁 选择图片", width=120, command=self.choose_file).grid(row=0,column=0,padx=10)
        ctk.CTkButton(btn_frame,text="🔄 重新分析", width=120, command=self.reidentify).grid(row=0,column=1,padx=10)
        ctk.CTkButton(btn_frame,text="💾 保存结果", width=120, command=self.save_report).grid(row=0,column=2,padx=10)

        self.advice_card = ctk.CTkFrame(self.left_card, fg_color="#0d2342")
        self.advice_card.pack(fill="x", pady=10, padx=5)
        self.advice_label = ctk.CTkLabel(self.advice_card, text="AI心理建议", font=("微软雅黑",14,"bold"))
        self.advice_label.pack(pady=5)
        self.advice_text = ctk.CTkLabel(self.advice_card, text="请选择图片开始分析", font=("微软雅黑",12))
        self.advice_text.pack(pady=(0,10))

        self.right_frame = ctk.CTkFrame(self.main_frame, fg_color="#061529")
        self.right_frame.pack(side="left", padx=10, pady=10, fill="both", expand=True)

        self.result_card = ctk.CTkFrame(self.right_frame, fg_color="#0d2342", corner_radius=15)
        self.result_card.pack(fill="x", pady=10)
        self.icon_label = ctk.CTkLabel(self.result_card, text="😲", font=("Segoe UI Emoji",42))
        self.icon_label.pack(pady=(10,0))
        self.label_result = ctk.CTkLabel(self.result_card, text="等待识别", font=("微软雅黑",24,"bold"),
                                         text_color="#FFC107")
        self.label_result.pack()
        self.conf_label = ctk.CTkLabel(self.result_card, text="置信度: 0.00%", font=("微软雅黑",12),
                                       text_color="#4fc3f7")
        self.conf_label.pack(pady=(0,10))

        self.prob_card = ctk.CTkFrame(self.right_frame, fg_color="#0d2342", corner_radius=15)
        self.prob_card.pack(fill="both", pady=10, expand=True)
        self.prob_labels = []
        self.prob_bars = []
        for label in idx_to_label.values():
            frame = ctk.CTkFrame(self.prob_card, fg_color="#0d2342", height=28)
            frame.pack(fill="x", pady=3, padx=10)
            lbl = ctk.CTkLabel(frame, text=f"{label}: 0%", width=80)
            lbl.pack(side="left", padx=5)
            bar = ctk.CTkProgressBar(frame, width=280)
            bar.set(0)
            bar.pack(side="left", padx=5)
            self.prob_labels.append(lbl)
            self.prob_bars.append(bar)

    def choose_file(self,event=None):
        path = filedialog.askopenfilename(filetypes=[("图片文件","*.jpg *.png *.jpeg")])
        if path:
            self.run_prediction(path)

    def run_prediction(self,path):
        result = predict_image(path)
        if result[0] is None:
            return
            
        label, probs, img = result
        self.current_path = path
        self.current_label = label
        self.current_probs = probs
        self.show_image(img)
        self.label_result.configure(text=label)
        self.conf_label.configure(text=f"置信度: {probs[np.argmax(probs)]*100:.2f}%")
        self.show_probs(probs)
        self.advice_text.configure(text=advice_dict[label])
        
        emotion_icons = {
            "生气": "😠", "厌恶": "🤢", "害怕": "😨", 
            "开心": "😄", "中性": "😐", "伤心": "😢", "惊讶": "😲"
        }
        self.icon_label.configure(text=emotion_icons[label])

    def show_image(self,img):
        w,h = img.size
        scale = min(420/w,320/h)
        new_w, new_h = int(w*scale), int(h*scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        self.ctk_image = ctk.CTkImage(light_image=img, dark_image=img, size=(new_w, new_h))
        self.canvas.configure(image=self.ctk_image, text="")

    def show_probs(self,probs):
        for i,(lbl,bar) in enumerate(zip(self.prob_labels,self.prob_bars)):
            lbl.configure(text=f"{idx_to_label[i]}: {probs[i]*100:.2f}%")
            bar.set(probs[i])

    def reidentify(self):
        if self.current_path:
            self.run_prediction(self.current_path)

    def save_report(self):
        if not self.current_path:
            messagebox.showwarning("警告","请先选择图片识别！")
            return
        report_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("文本文件","*.txt")])
        if not report_path:
            return
        try:
            with open(report_path,"w",encoding="utf-8") as f:
                f.write(f"检测时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"图片路径：{os.path.basename(self.current_path)}\n")
                f.write(f"预测结果：{self.current_label}\n")
                f.write("情绪概率分布：\n")
                for i,p in enumerate(self.current_probs):
                    f.write(f"  {idx_to_label[i]}: {p*100:.2f}%\n")
                f.write(f"AI建议：{advice_dict[self.current_label]}\n")
            messagebox.showinfo("完成","报告已保存！")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {str(e)}")

if __name__=="__main__":
    app = EmotionApp()
    app.mainloop()