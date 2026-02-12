import sys
import torch
from llama import load_pretrained

required_python = (3, 11, 4)
if sys.version_info[:3] != required_python:
    raise RuntimeError(
        f"Python {required_python[0]}.{required_python[1]}.{required_python[2]} is required, "
        f"but found {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}."
    )

seed = 1337
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

sanity_data = torch.load("./sanity_check.data")
# text_batch = ["hello world", "hello neural network for NLP"]
# tokenizer here
sent_ids = torch.tensor([[101, 7592, 2088, 102, 0, 0, 0, 0],
                         [101, 7592, 15756, 2897, 2005, 17953, 2361, 102]])

# load our model
llama = load_pretrained("stories42M.pt")
with torch.no_grad():
    logits, hidden_states = llama(sent_ids)
    # print(f"logits: {logits}")
    # print(f"sanity value: {sanity_data['logits']}")
    assert torch.allclose(logits, sanity_data["logits"], atol=1e-5, rtol=1e-3)

    # print(f"logits: {hidden_states}")
    # print(f"sanity value: {sanity_data['hidden_states']}")
    assert torch.allclose(hidden_states, sanity_data["hidden_states"], atol=1e-5, rtol=1e-3)
    print("Your Llama implementation is correct!")
