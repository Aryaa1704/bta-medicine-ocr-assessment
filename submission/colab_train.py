"""Run this file in Google Colab after uploading the Dataset folder.
Expected: /content/Dataset/Train_Set and /content/Dataset/Train_Label.csv
Open-weight model; no paid API. GPU recommended.
"""
import os, random, argparse
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, Seq2SeqTrainer, Seq2SeqTrainingArguments

SEED=42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
MODEL='microsoft/trocr-base-handwritten'

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--root',default='/content/Dataset'); ap.add_argument('--out',default='/content/trocr-medicine'); a=ap.parse_args()
 df=pd.read_csv(os.path.join(a.root,'Train_Label.csv')).head(1200); df['path']=df.Images.map(lambda x: os.path.join(a.root,'Train_Set',x))
 df=df[df.path.map(os.path.exists)&df.Text.notna()].copy(); tr,va=train_test_split(df,test_size=.15,random_state=SEED,stratify=df.Text.where(df.Text.map(df.Text.value_counts())>=2,'__rare__'))
 proc=TrOCRProcessor.from_pretrained(MODEL); model=VisionEncoderDecoderModel.from_pretrained(MODEL)
 model.config.decoder_start_token_id=proc.tokenizer.cls_token_id; model.config.pad_token_id=proc.tokenizer.pad_token_id; model.config.eos_token_id=proc.tokenizer.sep_token_id
 def enc(batch):
  px=[proc(Image.open(p).convert('RGB'),return_tensors='np').pixel_values[0] for p in batch['path']]
  lab=proc.tokenizer(batch['Text'],padding='max_length',max_length=32,truncation=True).input_ids
  lab=[[x if x!=proc.tokenizer.pad_token_id else -100 for x in row] for row in lab]
  return {'pixel_values':px,'labels':lab}
 dtr=Dataset.from_pandas(tr[['path','Text']].reset_index(drop=True)).map(enc,batched=True,remove_columns=['path','Text']); dva=Dataset.from_pandas(va[['path','Text']].reset_index(drop=True)).map(enc,batched=True,remove_columns=['path','Text'])
 args=Seq2SeqTrainingArguments(output_dir=a.out,per_device_train_batch_size=4,per_device_eval_batch_size=4,gradient_accumulation_steps=4,num_train_epochs=3,learning_rate=5e-5,fp16=torch.cuda.is_available(),evaluation_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,metric_for_best_model='eval_loss',report_to='none',seed=SEED)
 trainer=Seq2SeqTrainer(model=model,args=args,train_dataset=dtr,eval_dataset=dva,tokenizer=proc)
 trainer.train(); trainer.save_model(a.out); proc.save_pretrained(a.out); print('saved',a.out)
if __name__=='__main__': main()
