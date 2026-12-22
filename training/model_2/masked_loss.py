"""Independent Pi0 flow path, audited against official commit 215abfb2.
Never instantiate/restore a model here. Full-valid mask reproduces official scalar loss.
Invalid labels/noise are canonicalized before the denoising input, not only reduction.
"""
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask

def validate_mask(mask, actions_shape):
    m=np.asarray(mask)
    if m.dtype!=np.bool_ or m.shape!=tuple(actions_shape):
        raise ValueError('action_loss_mask must be bool and exactly match actions shape')
    if not m.any():raise ValueError('All-zero action loss mask')

def _assert_positive(n):
    if int(n)<=0:raise ValueError('All-zero action loss mask')

def masked_mean(error, mask):
    if error.shape!=mask.shape or mask.dtype!=jnp.bool_:
        raise ValueError('Elementwise error and bool mask must have matching shapes')
    n=jnp.sum(mask,dtype=jnp.int32)
    # Also fails safely under jit; host validate_mask is called at the public interface.
    jax.debug.callback(_assert_positive,n,ordered=True)
    return jnp.sum(jnp.where(mask,error,0.0))/n

def elementwise_flow_error(model,rng,observation,actions,mask,*,train=False):
    if mask.shape!=actions.shape or mask.dtype!=jnp.bool_:raise ValueError('Invalid mask shape/dtype')
    preprocess_rng,noise_rng,time_rng=jax.random.split(rng,3)
    observation=_model.preprocess_observation(preprocess_rng,observation,train=train)
    batch_shape=actions.shape[:-2]
    noise=jax.random.normal(noise_rng,actions.shape)
    time=jax.random.beta(time_rng,1.5,1,batch_shape)*0.999+0.001
    # Invalid input labels must not affect valid predictions through cross-coordinate mixing.
    actions=jnp.where(mask,actions,0.0)
    noise=jnp.where(mask,noise,0.0)
    x_t=time[...,None,None]*noise+(1-time[...,None,None])*actions
    u_t=noise-actions
    prefix_tokens,prefix_mask,prefix_ar_mask=model.embed_prefix(observation)
    suffix_tokens,suffix_mask,suffix_ar_mask,adarms_cond=model.embed_suffix(observation,x_t,time)
    # Preserve possible leading state token in Pi0; only action-token time validity changes.
    valid_time=jnp.any(mask,axis=-1)
    leading=suffix_mask.shape[-1]-actions.shape[-2]
    suffix_mask=jnp.concatenate([suffix_mask[...,:leading],suffix_mask[...,leading:] & valid_time],axis=-1)
    input_mask=jnp.concatenate([prefix_mask,suffix_mask],axis=1)
    ar_mask=jnp.concatenate([prefix_ar_mask,suffix_ar_mask],axis=0)
    attn_mask=make_attn_mask(input_mask,ar_mask)
    positions=jnp.cumsum(input_mask,axis=1)-1
    (_,suffix_out),_=model.PaliGemma.llm([prefix_tokens,suffix_tokens],mask=attn_mask,positions=positions,adarms_cond=[None,adarms_cond])
    v_t=model.action_out_proj(suffix_out[:,-model.action_horizon:])
    return jnp.square(v_t-u_t)

def masked_flow_loss(model,rng,observation,actions,mask,*,train=False):
    return masked_mean(elementwise_flow_error(model,rng,observation,actions,mask,train=train),mask)
