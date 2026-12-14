"""FLaME: grounding language models for embodied reasoning of spatial processes.

The package is organised along the components of the method:

    data_plane        P_t = (G_t, mu_t, sigma_t^2) and the embodied state b_t
    scene_graph       the partially observed semantic graph
    memory            the hierarchical spatial memory M_t
    counterfactual    the intervention encoder and the transition network
    llm               memory adapter, prompt, action grammar and policy
    agent             the closed-loop embodied reasoning procedure
    perception        incremental scene graph construction
    realworld         adapters for the physical platform
    train, eval       the three training stages and the evaluation protocol
"""

__version__ = "1.0.0"
