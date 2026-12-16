# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Model command handlers, imported only for generate, audit, and select."""

from tastybench import workflows
from tastybench.data import read_jsonl
from tastybench.prompts import FINAL_PROMPT_SET
from tastybench.providers import DEFAULT_PROVIDER_HOST, Provider, ProviderConfig
from tastybench.schemas import PlanRecord


def make_provider(args):
    return Provider(
        ProviderConfig(
            model=args.model,
            base_url=args.base_url,
            approved_hosts=tuple(args.approved_host or (DEFAULT_PROVIDER_HOST,)),
            transport=args.transport,
            api_key_env=args.api_key_env,
            timeout_seconds=args.timeout_seconds,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            retries=args.retries,
        )
    )


def dispatch(args, data):
    common = dict(
        provider=make_provider(args),
        output_dir=args.output_dir,
        resume=args.resume,
        prompt_override=args.prompt_override,
    )
    if args.command == "generate":
        records = workflows.generate(
            data.problems, planner_id=args.planner_id, n_ideas=args.n_ideas, **common
        )
    elif args.command == "audit":
        plans = read_jsonl(args.plans, PlanRecord) if args.plans else data.plans
        records = workflows.audit(
            plans, data.problems, auditor_id=args.auditor_id, **common
        )
    else:
        records = workflows.select(
            data,
            selector_id=args.selector_id,
            config=args.config,
            n_orders=args.n_orders,
            order_seed=args.order_seed,
            **common,
        )
    return {
        "operation": args.command,
        "n_records": len(records),
        "n_errors": sum(bool(getattr(r, "error_kind", "")) for r in records),
        "prompt_policy": "custom" if args.prompt_override else FINAL_PROMPT_SET,
    }
