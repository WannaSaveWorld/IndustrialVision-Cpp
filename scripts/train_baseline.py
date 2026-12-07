from pathlib import Path
import os
os.environ['YOLO_CONFIG_DIR']=str(Path('.tools/ultralytics').resolve())
from industrialvision.model import train

if __name__=='__main__':
    train('data/neu',epochs=100,size=320,batch=32,project='artifacts/train_e2e')
