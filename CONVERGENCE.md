# Conditional convergence and test-problem certificates

## Exact-projection finite-dimensional result

Let C be a nonempty closed convex subset of R^d. Assume the solution set S of VI(F,C) is nonempty, and F is continuous, locally Lipschitz and pseudomonotone on R^d. Pseudomonotonicity means that <F(u),v-u> >= 0 implies <F(v),v-u> >= 0 for every u,v. A neighborhood containing every extrapolated and projected point suffices in place of R^d. These are mathematical assumptions, not properties inferred from a finite sample of function values.

Choose lambda_bar>0, rho and mu in (0,1), kappa>0, alpha_bar>=0, c>0 and p>1. Define a fixed-reference gradient mapping magnitude R_n=||x_n-P_C(x_n-tau F(x_n))||/[tau max(1,||x_n||)] with tau>0. For n>=1 set g_n=clip((1-R_n/R_(n-1))/kappa,0,1), interpreting a zero previous residual as termination. Define alpha_n=min(alpha_bar g_n, c/[(n+1)^p ||x_n-x_(n-1)||]), with zero displacement interpreted as a zero extrapolation; use alpha_0=0. Let e_n=alpha_n(x_n-x_(n-1)) and w_n=x_n+e_n. Thus sum ||e_n|| <= c sum(n+1)^(-p)<infinity.

Starting at lambda_bar, reduce lambda by rho until y_n=P_C(w_n-lambda F(w_n)) satisfies lambda ||F(w_n)-F(y_n)|| <= mu ||w_n-y_n||. Set x_(n+1)=P_C(w_n-lambda F(y_n)). If an exact solution is found, stop. Under the stated assumptions and exact arithmetic/projections, the sequence converges to an element of S. This is a consequence of established extragradient descent with summable perturbations, not a new convergence rate or a universal acceleration theorem.

### Proof

For s in S, <F(s),y_n-s> >=0. Pseudomonotonicity gives <F(y_n),y_n-s> >=0. Applying the projection characterization to y_n and x_(n+1), expanding squared norms, and bounding the cross term by the accepted line-search condition gives

||x_(n+1)-s||^2 <= ||w_n-s||^2 -(1-mu)(||w_n-y_n||^2+||x_(n+1)-y_n||^2).

Consequently ||x_(n+1)-s|| <= ||x_n-s||+||e_n||. Summability of e_n makes the distances bounded and convergent. The squared version has a summable additive error 2||x_n-s||||e_n||+||e_n||^2; hence both negative squared terms are summable. In particular w_n-y_n tends to zero, and w_n-x_n tends to zero.

The bounded w_n sequence and lambda<=lambda_bar imply bounded trial projection points because F is bounded on a compact neighborhood and projection is nonexpansive. Local Lipschitz continuity provides one finite L on the convex compact hull of these trial points. Every lambda<=mu/L passes the exact line search. Therefore it terminates and accepted steps satisfy lambda_n>=min(lambda_bar,rho mu/L)>0.

Take a subsequence with x_(n_j)->x_star and, after a further subsequence, lambda_(n_j)->lambda_star>0. Then w_(n_j), y_(n_j) -> x_star. Continuity of F and of projection in y_n=P_C(w_n-lambda_n F(w_n)) gives x_star=P_C(x_star-lambda_star F(x_star)); therefore x_star belongs to S. Distances to every s in S have a limit. Taking s=x_star and the convergent subsequence forces that limit to zero, so the full sequence converges.

The proof applies to any feedback g_n in [0,1] satisfying the same summable displacement constraint. It does not prove the proposed feedback is faster than fixed inertia. The code uses finite guards and an iteration/backtracking cap; those are finite-run safeguards and are not part of the asymptotic theorem.

## Inexact projections

A fixed KKT tolerance is not a summable projection point-error schedule and does not by itself establish asymptotic convergence. The numerical experiments report primal feasibility, stationarity/dual-sign and complementarity errors and independently recompute terminal projections at tighter tolerances. No theorem for the fixed-tolerance implementation is claimed. To extend the above proof, one would need controlled projection point errors and line-search slack whose accumulated perturbations are summable; such an extension is outside the theorem stated here.

## Nonmonotone pseudomonotone test certificate

On C=[-1,1]^d, let D=diag(logspace(0,log10(q),d)), q>=1. Let S consist of two-by-two skew-symmetric blocks [[0,-omega],[omega,0]]. Define M=D+S, G(x)=Mx, a(x)=2+sin(6x_1), and F(x)=a(x)G(x). Dimensions used here are even. Since a(x) is in [1,3] and D is positive definite, G is strongly monotone. If <F(u),v-u>>=0 then <G(u),v-u>>=0; monotonicity implies <G(v),v-u>>=0 and therefore <F(v),v-u>>=0. Thus F is pseudomonotone. This argument is valid for all R^d, not just sampled points.

At u=(0.5,0,...,0), v=(0.51,0,...,0), <F(v)-F(u),v-u>=(0.51[2+sin(3.06)]-0.5[2+sin(3)])0.01<0. Therefore F is not monotone, independently of q or omega. The unique VI solution is zero: F(0)=0, while testing the VI at y=0 yields -a(x)x^T D x<0 for x!=0. For the matched monotone controls, set a(x)=1 without changing D, S or C.

A conservative Lipschitz bound on the box is L=3(q+omega)+6(||diag(D)||_2+omega sqrt(d)) for F, and L=q+omega for G. It follows from ||M||<=q+omega, ||Mx||<=||diag(D)||_2+omega sqrt(d), and ||grad a||<=6. The fixed-step EG baseline uses mu/L. The fixed-step method evaluates the operator only at feasible points, so the bound on the box certifies its trial step. Its conservative bound may make it slow; this is a limitation of that baseline and is reported alongside the line-search EG baseline.

## Supplementary nonlinear operator family

The supplementary design was declared after the primary evaluation. It tests transfer of the unchanged solver settings to another operator structure and does not constitute a preregistered primary experiment. Let x_star have alternating coordinates 0.2 and -0.2, z=x-x_star, beta=0.5, and H(z)=Dz+beta z^[3]+Sz, with the cube applied coordinatewise. Define F(x)=[2+sin(6z_1)]H(z) on the same box. The Jacobian of the symmetric part is D+3 beta diag(z_i^2), bounded below by the identity. Thus H is strongly monotone; multiplication by the strictly positive scalar preserves pseudomonotonicity by the same implication used above. At x_star, F=0. Testing any purported solution at x_star proves uniqueness because z^T H(z)=z^T Dz+beta sum z_i^4>0 for z!=0. All functions are locally Lipschitz on the entire finite-dimensional space.

The pair u=x_star+0.5 e_1 and v=x_star+0.51 e_1 lies inside the box and yields a negative monotonicity inner product. This certificate is checked numerically and the analytic sign follows directly by substituting these two points into [2+sin(6z_1)](z_1+0.5 z_1^3). Independent validation reconstructs this formula separately from the solver class. Dimensions, diagonal ratios and skew strengths match the primary analytic grid, but five new seeds 4040 through 4044 are used. The four primary variants and Tseng baseline yield 450 additional runs. No solver parameter is tuned on these outcomes. Both analytic families are generated tests, not additional public datasets or evidence of cross-network generalization.

## Traffic application scope

The per-origin feasible set is {x>=0: Ax=b}. Aggregation gives v=Q sum_r x_r and the repeated normalized BPR costs F_r=t(v)/T0. For feasible flows, <F(x)-F(y),x-y>=[<t(v_x)-t(v_y),v_x-v_y>]/(QT0)>=0 because every BPR link time is nondecreasing. Extending link time using max(v,0) preserves this monotonicity outside the feasible set. Therefore this application is a monotone special case of the theorem. Demand multipliers are scenarios on the same network, not additional independent public datasets.
