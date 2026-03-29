from BrainClasses import *
from src.paths import RESULTROOT, WEIGHTROOT, DATAROOT, ACTVROOT, LOGROOT, ANALYSISROOT

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.metrics import accuracy_score

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
script_name = os.path.basename(__file__).split('.')[0]

'''
This script runs the probing task on a set of models and datasets. It loads the model and dataset,
 runs the probing task, and saves the results to a file. 
 The script also handles command line arguments for specifying the model, dataset, and other parameters.
'''
def load_jsonl(file_path):
    """
    Load a JSONL file and return a list of dictionaries.
    """
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def probe_classifier(actv_df, test_size=0.2, random_state=42):
    """
    Train a linear classifier (Logistic Regression) on the activations DataFrame.
    
    :param actv_df: pd.DataFrame with at least 'embedding' and 'label' columns
    :return: test accuracy
    """
    # 1. 准备输入和标签
    X = np.stack(actv_df['embedding'].values)  # shape: (num_samples, embedding_dim)
    y = actv_df['label'].values

    # 2. 拆分训练集/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # 3. 初始化并训练线性分类器
    clf = LogisticRegression(max_iter=1000, solver='liblinear')  # 可替换为其他 solver
    clf.fit(X_train, y_train)

    # 4. 在测试集上评估
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    # print(f'Test Accuracy: {acc:.4f}')
    return acc

def main(raw_args = None,checkpoint = None):

    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--source_model', type=str, default='pythia-410m', help='Model name')
    parser.add_argument('--checkpoint', type=int, default=checkpoint, help='Checkpoint number')
    parser.add_argument('--actv_cache_setting', type = str, default = 'false')

    parser.add_argument('--sent_embed', default='mean-tok', type=str, help='How to obtain sentence embeddings')

    parser.add_argument('--dataset', type=str, default='GLUE', help='Dataset name')
    parser.add_argument('--task', type=str, default='stsb', help='Task name')
    
    parser.add_argument('--RESULTROOT', default=RESULTROOT, type=str, help='Root directory for storing results')
    parser.add_argument('--WEIGHTROOT', default=WEIGHTROOT, type=str, help='Root directory for storing weights')
    parser.add_argument('--ACTVROOT', default=ACTVROOT, type=str, help='Root directory for storing model activations')
    parser.add_argument('--LOGROOT', default=LOGROOT, type=str, help='Root directory for storing logs')
    parser.add_argument('--ANALYSISROOT', default=ANALYSISROOT, type=str, help='Root directory for storing analysis results')

    parser.add_argument('--save_results', type=lambda x: (str(x).lower() == 'true'), default=True, help='Whether to save the results')

    args = parser.parse_args(raw_args)

    ann = ANNEncoder(args.source_model,
                        args.sent_embed,
                        checkpoint=args.checkpoint,
                        actv_cache_setting=args.actv_cache_setting,
                        actv_cache_path=args.ACTVROOT,
                        )