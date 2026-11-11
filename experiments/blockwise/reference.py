"""Independent sequential recurrence; code stores S as [batch,d_p,K]."""
from typing import Tuple
import torch


@torch.jit.script
def token_reference(z: torch.Tensor, valid: torch.Tensor, anchors: torch.Tensor,
                    state: torch.Tensor, nu: torch.Tensor, rho: float,
                    beta_max: float, kappa: float, lam: float, alpha: float,
                    tau: float, radius: float, eps: float
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, length, dim = z.shape
    k = anchors.shape[-1]
    qs = torch.empty((batch,length,k),dtype=z.dtype,device=z.device)
    ss = torch.empty((batch,length+1,dim,k),dtype=z.dtype,device=z.device)
    ns = torch.empty((batch,length+1,k),dtype=z.dtype,device=z.device)
    ms = torch.empty((batch,length,dim,k),dtype=z.dtype,device=z.device)
    ss[:,0] = state
    ns[:,0] = nu
    for t in range(length):
        beta = beta_max * nu / (nu+kappa)
        mixed = anchors * (1.0-beta.unsqueeze(1)) + state * beta.unsqueeze(1)
        m = mixed / torch.linalg.vector_norm(mixed,ord=2,dim=1,keepdim=True).clamp_min(eps)
        q = torch.softmax(torch.bmm(z[:,t:t+1],m).squeeze(1)/tau,dim=-1)
        q = q * valid[:,t:t+1]
        # Own current q and current state, recomputed at every position.
        gradient = state*q.unsqueeze(1)-z[:,t].unsqueeze(-1)*q.unsqueeze(1)+lam*(state-anchors)
        candidate = state-alpha*gradient
        candidate = candidate / (torch.linalg.vector_norm(candidate,ord=2,dim=1,keepdim=True)/radius).clamp_min(1.0)
        state = torch.where(valid[:,t].view(batch,1,1),candidate,state)
        nu = torch.where(valid[:,t:t+1],rho*nu+q,nu)
        qs[:,t] = q
        ss[:,t+1] = state
        ns[:,t+1] = nu
        ms[:,t] = m
    return qs, ss, ns, ms, state


def parameters(r):
    return (float(r.rho_beta),float(r.beta_max),float(r.kappa_beta),float(r.lambda_sa),
            float(r.state_step_size),float(r.prototype_temperature),float(r.state_radius),float(r.eps_m))


def reference(r,z,valid,state=None,nu=None):
    batch=z.shape[0]
    if state is None:state=torch.zeros(batch,r.projection_dim,r.num_prototypes,dtype=z.dtype,device=z.device)
    if nu is None:nu=torch.zeros(batch,r.num_prototypes,dtype=z.dtype,device=z.device)
    anchors=r.anchors.detach().to(device=z.device,dtype=z.dtype).unsqueeze(0)
    return token_reference(z,valid,anchors,state,nu,*parameters(r))


def block_matching_trace(r,z,valid,state,nu):
    """Reconstruct the native predictor trajectory used by the corrector.

    This is a pre-token matching state, not a per-token committed block state.
    Final committed state comes exclusively from native _route_chunk.
    """
    anchors=r.anchors.detach().unsqueeze(0)
    beta=r.beta_max*nu/(nu+r.kappa_beta)
    m0=anchors*(1-beta.unsqueeze(1))+state*beta.unsqueeze(1)
    m0=r._stable_l2(m0,dim=1,eps=r.eps_m)
    q0=torch.softmax(torch.bmm(z,m0)/r.prototype_temperature,dim=-1)*valid.unsqueeze(-1)
    gradients=((state.unsqueeze(1)-z.unsqueeze(-1))*q0.unsqueeze(2)+
               r.lambda_sa*(state.unsqueeze(1)-anchors.unsqueeze(1)))*valid[:,:,None,None]
    trajectory=state.unsqueeze(1)-r.state_step_size*(gradients.cumsum(1)-gradients)
    trajectory=trajectory/(torch.linalg.vector_norm(trajectory,dim=2,keepdim=True)/r.state_radius).clamp_min(1)
    before=valid.float().cumsum(1)-valid.float()
    rho=nu.new_tensor(r.rho_beta)
    weighted=q0*rho.pow(-(before+1)).unsqueeze(-1)
    nt=rho.pow(before).unsqueeze(-1)*(nu.unsqueeze(1)+weighted.cumsum(1)-weighted)
    bt=r.beta_max*nt/(nt+r.kappa_beta)
    mixed=anchors.unsqueeze(1)*(1-bt.unsqueeze(2))+trajectory*bt.unsqueeze(2)
    m=r._stable_l2(mixed,dim=2,eps=r.eps_m)
    return trajectory,nt,m
