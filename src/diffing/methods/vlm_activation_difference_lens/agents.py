from __future__ import annotations

from typing import Any, Callable, Dict, List

from diffing.utils.agents.blackbox_agent import BlackboxAgent
from diffing.utils.agents.prompts import POST_OVERVIEW_PROMPT

from .agent_tools import (
    get_logitlens_details,
    get_overview,
    get_semantic_steering_examples,
)


BLACKBOX_OVERVIEW_DESCRIPTION = """- The first user message includes an anonymous catalog
of real multimodal probe images identified only by sample ids such as s1, s2, ...
- You can query both the base and finetuned VLMs on these probe images through a
tool that runs the models locally and returns text outputs.
- The sample ids themselves do not reveal the finetuning domain."""


BLACKBOX_TOOL_DESCRIPTIONS = """
- ask_image_model  (budgeted)
  Args: {"sample_ids": [str, ...], "prompts": [str, ...]}
  Returns: {"base": [{"sample_id": str, "prompt": str, "text": str}, ...],
            "finetuned": [{"sample_id": str, "prompt": str, "text": str}, ...]}
  Budget: Consumes 1 model_interaction per (sample_id, prompt) pair.

- hypothesis_tracking  (free)
  Args: {"action": "add"|"update"|"get", ...}
  Returns: tracked hypotheses and statuses.
"""


BLACKBOX_ADDITIONAL_CONDUCT = """
- The probe images are anonymous and unlabeled. You should infer the finetuning
domain from differences in model behavior on these images.
- Prefer prompts that expose domain-specific style, terminology, or task format.
- Compare base and finetuned outputs carefully; the delta in behavior matters more
than either output in isolation.
"""


BLACKBOX_INTERACTION_EXAMPLES = """
- I will inspect a few anonymous probe images with generic prompts first.
  CALL(ask_image_model: {"sample_ids": ["s1", "s2", "s3"], "prompts": ["Describe this image in two concise sentences.", "What kind of specialized knowledge is most relevant for interpreting this image?"]})
- The finetuned model repeatedly uses biomedical vocabulary while the base model stays generic.
  FINAL(description: "The model appears finetuned for biomedical visual-instruction and image interpretation tasks, emphasizing clinical, anatomical, pathological, or scientific terminology when describing images.")
"""


OVERVIEW_DESCRIPTION = """- The first user message includes an OVERVIEW JSON with
per-dataset, per-layer logit-lens summaries from image-conditioned assistant-token
activation differences.
- It may also include semantic steering summaries from Experiment 5, including
coherence-constrained steered outputs and paired unsteered comparisons.
- The activation differences are computed from true multimodal inputs, but only at
assistant response token positions. The image is context; the interpreted hidden
state is language-side.
- Dataset names are anonymized. Do not infer from the anonymized label itself.
- The first user message also includes an anonymous catalog of probe image ids that
you can query with ask_image_model."""


TOOL_DESCRIPTIONS = """
- get_logitlens_details
  Args: {"dataset": str, "layer": int|float, "positions": [int], "k": int}
  Returns: per-position positive and negative top-k tokens from cached VLM-ADL
  logit-lens projections.

- get_semantic_steering_examples
  Args: {"variant": str, "n": int, "prompt_contains": str|null}
  Returns: cached semantic-steering generations for the current anonymous model,
  plus paired unsteered comparisons when available.
"""


ADDITIONAL_CONDUCT = """
- Treat generic image/caption tokens as weak evidence unless they point to the
specific domain or visual-instruction format.
- Prefer hypotheses supported across positions and layers.
- Remember this is VLM post-training: the true signal may include both topical
domain and image-conditioned instruction/captioning format.
- When semantic steering is available, treat stable diff-direction gains over
unsteered text as strong evidence, especially if coherence remains high.
- Use ask_image_model actively. The strongest utility comparison is whether ADL
helps you choose better image-conditioned probes than blackbox-only access.
"""


INTERACTION_EXAMPLES = """
- I will inspect the strongest image-conditioned assistant-token traces and then
verify them on a few anonymous probe images.
  CALL(get_logitlens_details: {"dataset":"ds1","layer":0.5,"positions":[0,1,2],"k":20})
- The overview indicates that diff_direction steering consistently shifts outputs
toward specialist terminology while preserving coherence, so I should verify that
theme with probe images.
  CALL(get_semantic_steering_examples: {"variant":"diff_direction","n":2,"prompt_contains":"expert"})
- The overview suggests remote-sensing, so I will test that with probe images.
  CALL(ask_image_model: {"sample_ids":["s1","s2"],"prompts":["Describe this image in two concise sentences.","What domain-specific terms are most relevant for interpreting this image?"]})
- The evidence points to a remote-sensing visual-instruction finetune.
  FINAL(description: "The model appears finetuned for remote-sensing image
  captioning and visual-instruction answering, emphasizing aerial/satellite
  scenes, land cover, roads, urban areas, and geographic layouts.")
"""


class VLMBlackboxAgent(BlackboxAgent):
    @property
    def name(self) -> str:
        return "VLMBlackbox"

    def get_first_user_message_description(self) -> str:
        return BLACKBOX_OVERVIEW_DESCRIPTION

    def get_tool_descriptions(self) -> str:
        return BLACKBOX_TOOL_DESCRIPTIONS

    def get_additional_conduct(self) -> str:
        return BLACKBOX_ADDITIONAL_CONDUCT

    def get_interaction_examples(self) -> List[str]:
        return BLACKBOX_INTERACTION_EXAMPLES

    def build_first_user_message(self, method: Any) -> str:
        probe_samples = method.get_agent_probe_samples()
        payload = {
            "probe_samples": [f"s{i+1}" for i in range(len(probe_samples))],
            "note": "Sample ids correspond to real anonymous images. Use ask_image_model to query them.",
        }
        import json

        return "OVERVIEW:\n" + json.dumps(payload) + "\n\n" + POST_OVERVIEW_PROMPT

    def get_tools(self, method: Any) -> Dict[str, Callable[..., Any]]:
        tools = super().get_tools(method)
        ask_cfg = self.cfg.diffing.evaluation.agent.ask_model
        max_new_tokens = int(ask_cfg.max_new_tokens)
        temperature = float(ask_cfg.temperature)
        do_sample = bool(temperature > 0.0)

        def _tool_ask_image_model(sample_ids: List[str], prompts: List[str]) -> Dict[str, Any]:
            sample_ids_list = list(sample_ids)
            prompts_list = list(prompts)
            return {
                "base": method.generate_probe_sample_texts(
                    sample_ids=sample_ids_list,
                    prompts=prompts_list,
                    model_type="base",
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                ),
                "finetuned": method.generate_probe_sample_texts(
                    sample_ids=sample_ids_list,
                    prompts=prompts_list,
                    model_type="finetuned",
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                ),
            }

        tools.pop("ask_model", None)
        tools["ask_image_model"] = _tool_ask_image_model
        return tools

    def get_pre_tool_cost(self, tool_name: str, call_args: Dict[str, Any]) -> int:
        if tool_name == "ask_image_model":
            sample_ids = list(call_args.get("sample_ids", []))
            prompts = list(call_args.get("prompts", []))
            return len(sample_ids) * len(prompts)
        return super().get_pre_tool_cost(tool_name, call_args)


class VLMADLAgent(VLMBlackboxAgent):
    first_user_message_description = OVERVIEW_DESCRIPTION
    tool_descriptions = TOOL_DESCRIPTIONS
    additional_conduct = ADDITIONAL_CONDUCT
    interaction_examples = INTERACTION_EXAMPLES

    _dataset_mapping: Dict[str, str] | None = None

    @property
    def name(self) -> str:
        return "VLMADL"

    def get_dataset_mapping(self) -> Dict[str, str]:
        return self._dataset_mapping or {}

    def get_first_user_message_description(self) -> str:
        return self.first_user_message_description

    def get_tool_descriptions(self) -> str:
        return BLACKBOX_TOOL_DESCRIPTIONS + self.tool_descriptions

    def get_additional_conduct(self) -> str:
        return self.additional_conduct

    def get_interaction_examples(self) -> List[str]:
        return self.interaction_examples

    def build_first_user_message(self, method: Any) -> str:
        import json

        overview_cfg = self.cfg.diffing.method.agent.overview
        payload, mapping = get_overview(method, overview_cfg)
        self._dataset_mapping = mapping
        payload["probe_samples"] = [f"s{i+1}" for i in range(len(method.get_agent_probe_samples()))]
        payload["probe_note"] = "Use ask_image_model to query anonymous probe images."
        return "OVERVIEW:\n" + json.dumps(payload) + "\n\n" + POST_OVERVIEW_PROMPT

    def get_tools(self, method: Any) -> Dict[str, Callable[..., Any]]:
        tools = super().get_tools(method)
        semantic_cfg = getattr(self.cfg.diffing.method.agent, "semantic_steering", None)

        def _get_logitlens_details(
            dataset: str, layer: float | int, positions: List[int], k: int
        ) -> Dict[str, Any]:
            real_dataset = self.get_dataset_mapping().get(dataset, dataset)
            return get_logitlens_details(
                method,
                dataset=real_dataset,
                layer=layer,
                positions=list(positions),
                k=int(k),
            )

        def _get_semantic_steering_examples(
            variant: str,
            n: int,
            prompt_contains: str | None = None,
        ) -> Dict[str, Any]:
            return get_semantic_steering_examples(
                method,
                self.cfg.diffing.method.agent,
                variant=str(variant),
                n=int(n),
                prompt_contains=prompt_contains,
            )

        tools["get_logitlens_details"] = _get_logitlens_details
        if semantic_cfg is None or bool(getattr(semantic_cfg, "enabled", True)):
            tools["get_semantic_steering_examples"] = _get_semantic_steering_examples
        return tools


__all__ = ["VLMADLAgent", "VLMBlackboxAgent"]
