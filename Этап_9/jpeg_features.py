"""Группировка модулей AC по частоте и активности без обращения к метке класса."""
import numpy as np

# Всего 32 группы. Строки 0–7 содержат семь полос и сводную гистограмму.
# В строках 8–31 учтён контекст каждого блока.
FREQUENCY = np.arange(1,64)
BAND = np.searchsorted([2,5,9,14,20,35],FREQUENCY)
CENTERS = np.array([2,3,5,7,9,11,13,15])


def group_ids(amplitudes):
    """Адреса в гистограммах. Блоки можно переставлять целиком."""
    ac = np.asarray(amplitudes)
    if ac.ndim!=2 or ac.shape[1]!=63 or not np.issubdtype(ac.dtype,np.integer) or (ac<0).any():
        raise ValueError("Ожидаются 63 модуля AC на блок")
    # Сохраняем только ненулевые позиции. Единицы нужны для тройки 1, 2, 3.
    nz = np.count_nonzero(ac,axis=1)
    available = np.count_nonzero(ac>=2,axis=1)
    i,k = np.nonzero(ac)
    band = BAND[k]
    activity = np.searchsorted([1,2,4,7,12,20,32],available)[i]
    freq = k+1
    sparsity = np.searchsorted([.15,.35,.55,.75,1.,1.35,2.],freq/nz[i])
    tail = np.searchsorted([.25,.5,.75,1.,1.35,2.,3.],freq/np.maximum(available[i],1))
    return i,k,np.stack([band,activity+8,sparsity+16,tail+24])*18


def histogram(ids,values):
    slots = ids + np.minimum(values,17)
    result = np.bincount(slots.ravel(),minlength=32*18).reshape(32,18)
    result[7] = result[:7].sum(axis=0)
    return result


def descriptors(counts):
    """Нормированные остатки и логарифмы массы троек по 32 группам."""
    h = np.asarray(counts,dtype=np.float64)
    if h.ndim!=3 or h.shape[1:]!=(32,18) or (h<0).any() or not np.isfinite(h).all():
        raise ValueError("Некорректная гистограмма контекста JPEG")
    a,b,c = (h[:,:,CENTERS+d] for d in (-1,0,1))
    residual = (b-np.sqrt(a*c))/np.sqrt(1+b+(a+c)/2)
    density = np.log1p(a+b+c)
    return np.concatenate([residual,density],axis=1).astype(np.float32)


def features(ac):
    ac = np.asarray(ac)
    i,k,ids = group_ids(ac)
    return descriptors(histogram(ids,ac[i,k])[None])
