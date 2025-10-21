import requests
import os
import sys

model_name = 'Qwen3-0.6B-Q8_0.gguf'
# 尝试不同的URL来源
urls = [
    f'https://huggingface.co/reach-vb/Qwen3-0.6B-GGUF/resolve/main/{model_name}',
    f'https://huggingface.co/models/download/Qwen3-0.6B-GGUF/main/{model_name}',
    f'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/{model_name}'
]

models_dir = './models'
os.makedirs(models_dir, exist_ok=True)
file_path = os.path.join(models_dir, model_name)

print(f'开始下载 {model_name} 到 {file_path}')

for url in urls:
    try:
        print(f'尝试从 {url} 下载...')
        response = requests.get(url, stream=True, timeout=30)
        
        # 检查响应状态
        if response.status_code != 200:
            print(f'URL {url} 返回状态码: {response.status_code}, 尝试下一个URL...')
            continue
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(file_path, 'wb') as f:
            for data in response.iter_content(chunk_size=8192):
                downloaded += len(data)
                f.write(data)
                if total_size > 0:
                    progress = (downloaded / total_size) * 100
                    print(f'下载进度: {progress:.1f}%', end='\r')
        
        print(f'\n下载完成: {file_path}')
        file_size = os.path.getsize(file_path)
        print(f'文件大小: {file_size} bytes ({file_size / 1024 / 1024:.2f} MB)')
        
        # 验证文件是否有合理的大小
        if file_size < 100 * 1024 * 1024:  # 小于100MB可能是错误页面
            print('警告: 文件大小可能不正确，可能下载的是错误页面而不是模型文件')
        else:
            print('模型下载成功!')
        
        sys.exit(0)
        
    except Exception as e:
        print(f'从 {url} 下载时出错: {e}')
        continue

print('所有URL都尝试失败，请手动从Hugging Face下载模型')
sys.exit(1)