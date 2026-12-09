import argparse
import pandas as pd
from .pipeline import ROOT,load_predictor,predict_frame,make_submission

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default=str(ROOT/'data/test.csv'))
    p.add_argument('--output',default=str(ROOT/'submissions/submission.csv'))
    p.add_argument('--template',default=None)
    p.add_argument('--model',default=str(ROOT/'models/pipeline.joblib'))
    args=p.parse_args()
    model=load_predictor(args.model); x=pd.read_csv(args.input)
    out=make_submission(model,x,pd.read_csv(args.template)) if args.template else predict_frame(x,model)
    out.to_csv(args.output,index=False)
    print(f'Сохранено {len(out)} строк: {args.output}')
if __name__=='__main__': main()
