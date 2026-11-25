"""Правила наследования для подтверждённых событий Analysis.
Не определяет события по траекториям и не изменяет исходные данные.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Aggregate:
    id: str
    size: int
    origin_frame: int
    permanent: bool = False
    parents: tuple[str, ...] = ()

@dataclass(frozen=True)
class Transition:
    closed_ids: tuple[str, ...]
    children: tuple[Aggregate, ...]
    onset_frame: int
    confirmed_frame: int
    notes: tuple[str, ...]


def validate(parents, new_ids, onset, confirmed, dt):
    if dt <= 0 or onset < 0 or (confirmed-onset)*dt < 300:
        raise ValueError('Event must be confirmed after 300 seconds')
    old = [p.id for p in parents]
    if len(set(old+list(new_ids))) != len(old)+len(new_ids):
        raise ValueError('Aggregate IDs must be distinct')
    if any(p.size < 2 or not 0 <= p.origin_frame <= onset for p in parents):
        raise ValueError('Invalid parent aggregate')


def child(id, size, source, parents, onset, confirmed, dt):
    origin = source.origin_frame if source else onset
    permanent = bool(source and source.permanent) or (confirmed-origin)*dt >= 1800
    return Aggregate(id, size, origin, permanent, tuple(p.id for p in parents))


def merge(a, b, new_id, onset, confirmed, dt=5):
    parents=(a,b)
    validate(parents,(new_id,),onset,confirmed,dt)
    if abs(a.size-b.size)<=2:
        source=min(parents,key=lambda p:(p.origin_frame,not p.permanent,p.id))
        reason='older_parent'
    else:
        source=max(parents,key=lambda p:p.size)
        reason='larger_parent'
    c=child(new_id,a.size+b.size,source,parents,onset,confirmed,dt)
    return Transition((a.id,b.id),(c,),onset,confirmed,(f'{reason}:{source.id}',))


def split(parent, sizes, new_ids, onset, confirmed, dt=5):
    sizes=tuple(sizes); new_ids=tuple(new_ids)
    if len(sizes)!=2 or len(new_ids)!=2 or min(sizes)<2 or sum(sizes)!=parent.size:
        raise ValueError('Split requires two aggregates and conserved population; singleton detachment is separate')
    validate((parent,),new_ids,onset,confirmed,dt)
    if parent.size<=6:
        sources=(None,None); reason='small_parent_reset_both'
    elif abs(sizes[0]-sizes[1])<=2:
        sources=(parent,parent); reason='balanced_split_inherit_both'
    else:
        sources=tuple(parent if s==max(sizes) else None for s in sizes); reason='unbalanced_split_inherit_larger'
    children=tuple(child(i,s,p,(parent,),onset,confirmed,dt) for i,s,p in zip(new_ids,sizes,sources))
    return Transition((parent.id,),children,onset,confirmed,(reason,)+tuple(f'{c.id}: '+('inherited' if p else 'new_lifecycle') for c,p in zip(children,sources)))
