"""Fixed-family reference worker; receives no external test labels."""
import argparse
from pathlib import Path
import time
from threadpoolctl import threadpool_limits
from ruzik_agent.data import load_task, write_submission
from ruzik_agent.models import PreparedModel
from ruzik_agent.worker import prediction
from ruzik_agent.io import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task')
    parser.add_argument('--family', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--time-column')
    parser.add_argument('--group-column')
    args = parser.parse_args()
    start = time.monotonic()
    task, train, test, _ = load_task(args.task)
    root = Path(args.run_dir)
    root.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=args.threads):
        context = {**task.context(), 'time_column': args.time_column, 'group_column': args.group_column}
        model = PreparedModel({'family': args.family}, context, args.seed, args.threads)
        model.fit(train[task.features], train[task.target])
        write_submission(task, test, prediction(model, test[task.features], task.context()), args.output)
    write_json(root/'report.json', {'final_fit': {'status': 'ok'}, 'family': args.family, 'seconds': time.monotonic()-start})


if __name__ == '__main__':
    main()
