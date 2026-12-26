
import os,time; c=os.environ['CS_WORKDIR']+'/.cache/'; exec(open(c+'rel_head.py').read()); from multicell import *; from anchor import *; from evaluate2 import XX,load_base
TH=pickle.load(open(c+'UNF3.pkl','rb')); P=load_base(load,out); PTR,PVA=drop(20000,1),drop(20000,2)
