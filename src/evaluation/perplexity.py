"""Evaluate perplexity of a causal language model on WikiText-2.

Loads the WikiText-2 test set, runs the model on sequential chunks,
computes per-token cross-entropy, and derives perplexity as exp(mean_loss).
"""

import logging

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def _load_wikitext2_test(tokenizer: PreTrainedTokenizer):
    """Load and tokenize the WikiText-2 test set.

    Args:
        tokenizer: The model's tokenizer.

    Returns:
        Tokenized test data with input_ids attribute.
    """
    logger.info("Loading WikiText-2 test set")
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")
    return testenc


def _eval_ppl_wikitext(
    model: PreTrainedModel,
    testenc,
    seqlen: int,
    device: torch.device,
    batch_size: int = 1,
) -> float:
    """Compute perplexity on tokenized WikiText-2 test data.

    Args:
        model: The causal language model.
        testenc: Tokenized test data with input_ids.
        seqlen: Sequence length for chunking.
        device: Device to run evaluation on.
        batch_size: Evaluation batch size.

    Returns:
        Perplexity score (lower is better).
    """
    test_ids = testenc.input_ids
    nsamples = test_ids.numel() // seqlen

    nlls = []
    logger.info("Evaluating perplexity — %d samples, seqlen=%d", nsamples, seqlen)

    for i in range(0, nsamples, batch_size):
        j = min(i + batch_size, nsamples)
        inputs = test_ids[:, (i * seqlen) : (j * seqlen)].to(device)
        inputs = inputs.reshape(j - i, seqlen)

        lm_logits = model(inputs).logits

        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]

        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )

        neg_log_likelihood = loss.float() * seqlen * (j - i)
        nlls.append(neg_log_likelihood)

        if i % 50 == 0:
            logger.debug("Processed sample %d / %d", i, nsamples)

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen))
    torch.cuda.empty_cache()

    return ppl.item()


def eval_ppl(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    device: torch.device,
) -> float:
    """Evaluate perplexity on WikiText-2.

    Args:
        model: The causal language model (must have a `seqlen` attribute).
        tokenizer: The model's tokenizer.
        device: Device for evaluation.

    Returns:
        Perplexity on the WikiText-2 test set.
    """
    testenc = _load_wikitext2_test(tokenizer)

    with torch.no_grad():
        ppl = _eval_ppl_wikitext(model, testenc, model.seqlen, device)

    logger.info("WikiText-2 perplexity: %.2f", ppl)
    return ppl
