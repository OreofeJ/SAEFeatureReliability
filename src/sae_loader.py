# Responsible for loading the model and SAE.
import torch
import random
import numpy as np

from sae_lens import SAE
from transformer_lens import HookedTransformer

RANDOM_SEED = 77
MODEL_NAME = "google/gemma-2-2b"
SAE_RELEASE = "gemma-2-2b-res-matryoshka-dc"
SAE_ID = "blocks.12.hook_resid_post"
HOOK_NAME = "blocks.12.hook_resid_post"


def set_seed(seed=RANDOM_SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_model():

    model = HookedTransformer.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device="cuda",
        center_writing_weights=False
    )

    model.eval()

    return model

def load_sae():

    sae, cfg_dict, sparsity = SAE.from_pretrained(
        release=SAE_RELEASE,
        sae_id=SAE_ID,
        device="cpu"
    )

    sae = sae.to(
        device="cuda",
        dtype=torch.float32
    )

    sae.eval()

    metadata = sae.cfg.metadata

    assert metadata["hook_name"] == HOOK_NAME

    assert sae.cfg.d_in == 2304

    assert sae.cfg.d_sae == 32768

    return sae

def load_experiment():

    set_seed()

    model = load_model()

    sae = load_sae()

    return model, sae
