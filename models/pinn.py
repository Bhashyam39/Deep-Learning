"""Differentiable heat equation, initial-condition and boundary losses for the PINN."""
import numpy as np
import torch


PHYSICS = dict(rho=8220.0, cp=435.0, k=11.4, ambient_K=300.0,
               h=50.0, emissivity=0.3, sigma=5.6704e-8,
               power_W=500.0, absorptivity=0.4, radius_m=0.0015,
               speed_m_s=0.01, laser_x0_m=0.005, laser_y_m=0.005)
LENGTHS = (0.040, 0.010, 0.006)
DURATION = 3.0


def gradient(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def pde_residual(model, x):
    """Dimensionless residual: u_t' - alpha*tau*sum(u_x'x'/L^2).

    T = mean + std*u; dividing the dimensional equation by
    rho*cp*std/tau cancels std, and preserves the chain rule.
    """
    x = x.detach().requires_grad_(True)
    u = model(x)
    first = gradient(u, x)
    lap = sum(gradient(first[:, i:i+1], x)[:, i:i+1] / LENGTHS[i]**2
              for i in range(3))
    alpha = PHYSICS['k'] / (PHYSICS['rho'] * PHYSICS['cp'])
    return first[:, 3:4] - alpha * DURATION * lap


def sample_points(n, device, generator, near_laser=False):
    x = torch.rand((n, 4), device=device, generator=generator)
    if near_laser:
        # Half uniform, half near the moving heat source. This deliberately
        # changes the collocation sampling measure to resolve localized heat.
        m = n // 2
        t = x[:m, 3] * DURATION
        r = PHYSICS['radius_m']
        noise = torch.randn((m, 3), device=device, generator=generator)
        x[:m, 0] = (PHYSICS['laser_x0_m'] + PHYSICS['speed_m_s']*t + r*noise[:,0])/LENGTHS[0]
        x[:m, 1] = (PHYSICS['laser_y_m'] + r*noise[:,1])/LENGTHS[1]
        x[:m, 2] = 1 - (r*noise[:,2].abs()/LENGTHS[2])
        x[:m, :3].clamp_(1e-6, 1-1e-6)
    return x


def flux_residual(model, x, axis, sign, mean, std, laser=False, cooling_multiplier=1):
    x = x.detach().requires_grad_(True)
    u = model(x)
    T = mean + std*u
    grad = gradient(u, x)
    outward_flux = -PHYSICS['k'] * std * sign * grad[:,axis:axis+1]/LENGTHS[axis]
    loss_flux = PHYSICS['h']*(T-PHYSICS['ambient_K']) + (
        PHYSICS['emissivity']*PHYSICS['sigma']*(T**4-PHYSICS['ambient_K']**4))
    incoming = torch.zeros_like(T)
    if laser:
        t = x[:,3:4]*DURATION
        dx = x[:,0:1]*LENGTHS[0] - (PHYSICS['laser_x0_m']+PHYSICS['speed_m_s']*t)
        dy = x[:,1:2]*LENGTHS[1] - PHYSICS['laser_y_m']
        q0 = 2*PHYSICS['absorptivity']*PHYSICS['power_W']/(np.pi*PHYSICS['radius_m']**2)
        incoming = q0 * torch.exp(-2*(dx**2+dy**2)/PHYSICS['radius_m']**2)
    # Outward conduction = convection+radiation - incoming laser.
    # Conductive characteristic flux, consistent across all flux faces.
    flux_scale = PHYSICS['k']*std/PHYSICS['radius_m']
    return (outward_flux - cooling_multiplier*loss_flux + incoming)/flux_scale


def physics_losses(model, mean, std, args, device, generator):
    xp = sample_points(args.physics_points, device, generator, True)
    lp = pde_residual(model, xp).square().mean()
    xi = sample_points(args.initial_points, device, generator)
    xi[:,3] = 0
    li = (model(xi) - (PHYSICS['ambient_K']-mean)/std).square().mean()
    face_losses = []
    for axis, sign in ((0,-1),(0,1),(1,-1),(1,1),(2,1)):
        top = axis == 2
        x = sample_points(args.boundary_points, device, generator, top)
        x[:,axis] = 1 if sign == 1 else 0
        face_losses.append(flux_residual(model,x,axis,sign,mean,std,top,
                                         2 if top and args.boundary_model == "repository" else 1).square().mean())
    xb = sample_points(args.boundary_points, device, generator)
    xb[:,2] = 0
    if args.boundary_model == "paper":
        face_losses.append((model(xb)-(PHYSICS['ambient_K']-mean)/std).square().mean())
    else:
        face_losses.append(flux_residual(model,xb,2,-1,mean,std).square().mean())
    # Equal mean across six faces; paper mode uses bottom temperature residual.
    return lp, li, torch.stack(face_losses).mean()
