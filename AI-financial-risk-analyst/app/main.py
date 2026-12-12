"""Local JSON CLI: validated plans, deterministic analysis and grounded policy explanations."""
import argparse
import json
import sys
from app.config import Settings
from app.error_handler import error_response
from app.generation.task_router import TaskRouter
from app.initialization import initialize
from app.orchestration import Orchestrator

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', nargs='?')
    parser.add_argument('--init-index', action='store_true', help='Build/refresh the local policy index')
    parser.add_argument('--routing-check', action='store_true', help='Measure prompt/schema context without executing a plan')
    args = parser.parse_args(argv)
    if not args.request and not args.init_index:
        parser.error('Provide a request or --init-index')
    try:
        settings = Settings.from_env()
        if args.routing_check:
            router = TaskRouter(settings)
            prompt, schema = router.prompt(args.request or '')
            print(json.dumps(router.client.measure_context(prompt, schema)))
            return 0
        state = initialize(settings, index_policies=args.init_index)
        if not args.request:
            print(json.dumps({'status': state.data.status, 'policy_index': 'ready'}))
            return 0
        result = Orchestrator(state).run(args.request)
    except Exception as error:
        result = error_response('request', error, 'initialization')
    print(result.model_dump_json(indent=2))
    return 0 if result.status == 'success' else 1

if __name__ == '__main__':
    sys.exit(main())
