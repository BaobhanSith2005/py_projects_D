import torch
import time

# 生成一个大张量，放到 GPU 上
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)

# 测试矩阵乘法
start_time = time.time()
a = torch.randn(10000, 10000, device=device)
b = torch.randn(10000, 10000, device=device)
c = a @ b  # GPU 上的矩阵乘法
torch.cuda.synchronize()  # 等待 GPU 运算完成
end_time = time.time()

print(f"矩阵乘法耗时: {end_time - start_time:.2f} 秒")
print("张量设备:", c.device)
                     