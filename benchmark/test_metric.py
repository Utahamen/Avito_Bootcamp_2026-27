import numpy as np
import pandas as pd
if __package__:
    from .benchmark import Metric
else:
    from benchmark import Metric

def test_metric():
    rows=[('a','1',0,1),('a','2',3,1),('a','3',1,0),('b','1',0,4),('b','2',0,5),('c','1',1,1),('c','2',0,2)]
    d=pd.DataFrame(rows,columns=['search_id','item_id','target','score'])
    m=Metric(d);scores=[]
    for _,g in d.groupby('search_id'):
        ideal=g.sort_values(['target','item_id'],ascending=[False,True]).target.to_numpy()[:10]
        pred=g.sort_values(['score','item_id'],ascending=[False,True]).target.to_numpy()[:10]
        den=(ideal/np.log2(np.arange(len(ideal))+2)).sum()
        if den:scores.append((pred/np.log2(np.arange(len(pred))+2)).sum()/den)
    assert np.isclose(m.calc(d.score.to_numpy())['ndcg'],np.mean(scores))
    assert m.calc(d.target.to_numpy())['ndcg']==1.0

if __name__=='__main__':
    test_metric()
    print('metric check passed')
