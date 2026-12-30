import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

torch.manual_seed(42)
torch.set_num_threads(2)
OUT = Path(__file__).resolve().parent
NAMES = ['Rectangle', 'Ellipse']

def dataset(n, seed):
    rng = np.random.default_rng(seed)
    images, labels, boxes = [], [], []
    for _ in range(n):
        c = int(rng.integers(2))
        w, h = rng.integers(12, 27, size=2)
        x, y = rng.integers(2, 63-w), rng.integers(2, 63-h)
        im = Image.fromarray(rng.integers(0, 30, (64,64), dtype=np.uint8))
        draw = ImageDraw.Draw(im)
        shape = draw.rectangle if c == 0 else draw.ellipse
        shape((int(x),int(y),int(x+w-1),int(y+h-1)), fill=int(rng.integers(160,256)))
        images.append(np.asarray(im)/255.)
        labels.append(c)
        boxes.append([x/64,y/64,(x+w)/64,(y+h)/64])
    return (torch.tensor(np.array(images),dtype=torch.float32)[:,None],
            torch.tensor(labels),torch.tensor(boxes,dtype=torch.float32))

class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(2048,128),nn.ReLU())
        self.cls = nn.Linear(128,2)
        self.box = nn.Linear(128,4)
    def forward(self,x):
        f = self.features(x)
        return self.cls(f), self.box(f).sigmoid()

def iou(a,b):
    inter = (torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp(min=0).prod(1)
    area = lambda z: (z[:,2:]-z[:,:2]).clamp(min=0).prod(1)
    return inter/(area(a)+area(b)-inter+1e-8)

def main():
    train = dataset(1600,1); val = dataset(200,2); test = dataset(200,3)
    model = Detector(); opt = torch.optim.Adam(model.parameters(),lr=.001)
    ce = nn.CrossEntropyLoss(); reg = nn.SmoothL1Loss()
    def loss(p,b,y,t): return ce(p,y)+20*reg(b,t)
    hist=[]
    for epoch in range(15):
        model.train(); total=0
        for idx in torch.randperm(len(train[0])).split(64):
            x,y,t = [v[idx] for v in train]; opt.zero_grad()
            p,b=model(x); l=loss(p,b,y,t); l.backward(); opt.step(); total+=l.item()*len(idx)
        model.eval()
        with torch.no_grad():
            p,b=model(val[0]); vl=loss(p,b,val[1],val[2]).item()
        hist.append([total/1600,vl]); print(f'Epoch {epoch+1:02d}: train={hist[-1][0]:.4f} val={vl:.4f}')
    with torch.no_grad(): p,b=model(test[0]); pred=p.argmax(1); scores=iou(b,test[2])
    cm=torch.zeros(2,2,dtype=torch.int64)
    for y,z in zip(test[1],pred): cm[y,z]+=1
    print(f'Test classification accuracy: {(pred==test[1]).float().mean():.4f}')
    print(f'Mean IoU: {scores.mean():.4f}')
    print(f'IoU >= 0.5: {(scores>=.5).float().mean():.4f}')
    print(f'Correct class and IoU >= 0.5: {((scores>=.5)&(pred==test[1])).float().mean():.4f}')
    print('Confusion matrix (actual rows):',cm.tolist())
    plt.plot(range(1,16),np.array(hist)); plt.legend(['Training','Validation']); plt.xlabel('Epoch'); plt.ylabel('Combined loss'); plt.tight_layout(); plt.savefig(OUT/'loss.png',dpi=160); plt.close()
    fig,axs=plt.subplots(2,3,figsize=(9,6))
    for i,ax in enumerate(axs.flat):
        ax.imshow(test[0][i,0],cmap='gray',vmin=0,vmax=1,extent=(0,64,64,0))
        for box,color,style in [(test[2][i],'lime','-'),(b[i],'orange','--')]:
            x,y,r,d=box.numpy()*64; ax.add_patch(Rectangle((x,y),r-x,d-y,fill=False,color=color,linestyle=style,linewidth=2))
        ax.set_title(f'{NAMES[pred[i]]} | IoU {scores[i]:.2f}'); ax.axis('off')
    fig.suptitle('Green: ground truth | Orange dashed: predicted'); fig.tight_layout(); fig.savefig(OUT/'predictions.png',dpi=160); plt.close(fig)
    torch.save(model.state_dict(),OUT/'detector.pt')
if __name__=='__main__': main()
