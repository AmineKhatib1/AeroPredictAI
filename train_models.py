"""Entraîner les modèles alternatifs sur les features FD001 déjà préparées."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
MODEL_NAMES = {'rf':'Random Forest','extra':'Extra Trees','hist':'Histogram Gradient Boosting','ridge':'Ridge Regression'}


def evaluate(y, pred):
    return {'MAE':float(mean_absolute_error(y,pred)),
            'RMSE':float(np.sqrt(mean_squared_error(y,pred))),
            'R2':float(r2_score(y,pred))}


def predict_rul(model, x):
    # Une durée de vie restante ne peut pas être négative.
    return np.maximum(0.0, model.predict(x))

def neg_rmse(model, x, y):
    return -float(np.sqrt(mean_squared_error(y, predict_rul(model,x))))

def estimators():
    # Ridge est sensible aux échelles : la standardisation est apprise sur le train.
    return {
        'extra': ExtraTreesRegressor(n_estimators=100,max_depth=15,min_samples_leaf=4,random_state=42,n_jobs=-1),
        'hist': HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=31,learning_rate=.08,early_stopping=False,random_state=42),
        'ridge': make_pipeline(StandardScaler(),Ridge(alpha=10.0)),
    }


def train_models(root=ROOT):
    root=Path(root)
    base=joblib.load(root/'models/rul_model.pkl')
    train=pd.read_csv(root/'data/processed/train_features.csv').sort_values(['engine_id','cycle']).reset_index(drop=True)
    cols=list(base['features'])
    # Même découpage par moteur que le notebook initial, même cible RUL non plafonnée.
    assert not {'RUL','RUL_predicted','engine_id'}.intersection(cols)
    fit,val=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42).split(train,groups=train.engine_id))
    x=train[cols]; y=train['RUL']
    assert np.isfinite(x.to_numpy()).all() and np.isfinite(y.to_numpy()).all()
    assert not set(train.iloc[fit].engine_id)&set(train.iloc[val].engine_id)
    # Aucun accès au test officiel pendant le choix et l'entraînement.
    target=root/'models'/'alternatives'; target.mkdir(parents=True,exist_ok=True)
    for key,model in estimators().items():
        print(f'Entraînement : {MODEL_NAMES[key]}',flush=True)
        model.fit(x.iloc[fit],y.iloc[fit])
        metrics=evaluate(y.iloc[val],predict_rul(model,x.iloc[val]))
        # Importance par permutation sur validation, avant réentraînement final.
        sample=pd.Series(val).sample(n=min(1200,len(val)),random_state=42).to_numpy()
        p=permutation_importance(model,x.iloc[sample],y.iloc[sample],scoring=neg_rmse,n_repeats=3,random_state=42,n_jobs=1)
        importance=dict(zip(cols,p.importances_mean.tolist()))
        # Modèle final : 100 moteurs du train, pas les moteurs du test.
        model.fit(x,y)
        bundle={k:v for k,v in base.items() if k not in ('model','model_name','test_metrics')}
        bundle.update(model=model,model_name=MODEL_NAMES[key],model_key=key,validation_metrics=metrics,permutation_importance=importance)
        temp=target/(key+'.tmp'); joblib.dump(bundle,temp,compress=3); temp.replace(target/(key+'.pkl'))
        print(f"Validation MAE={metrics['MAE']:.2f} | RMSE={metrics['RMSE']:.2f} | R²={metrics['R2']:.3f}",flush=True)
    print('Modèles sauvegardés. Random Forest original conservé.',flush=True)


if __name__=='__main__':
    train_models()
