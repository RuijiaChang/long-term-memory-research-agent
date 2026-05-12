"""Admin CLI for checkpoints, trace replay, and reading tasks."""

from __future__ import annotations

import argparse
import json

from shared.checkpointing import list_checkpoints, restore_checkpoint
from shared.tasks import PostgresTaskScheduler
from shared.tracing import PostgresTraceLogger, replay_timeline


def build_parser() -> argparse.ArgumentParser:
    """Build the admin CLI parser."""
    parser = argparse.ArgumentParser(description="Research agent admin utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list-checkpoints")
    list_parser.add_argument("--thread-id", required=True)

    restore_parser = subparsers.add_parser("restore-checkpoint")
    restore_parser.add_argument("--thread-id", required=True)
    restore_parser.add_argument("--checkpoint-id", required=True)

    replay_parser = subparsers.add_parser("replay-trace")
    replay_parser.add_argument("--postgres-dsn", required=True)
    replay_parser.add_argument("--run-id")
    replay_parser.add_argument("--thread-id")
    replay_parser.add_argument("--json", action="store_true")

    create_task = subparsers.add_parser("create-task")
    create_task.add_argument("--postgres-dsn", required=True)
    create_task.add_argument("--user-id", required=True)
    create_task.add_argument("--paper-id", required=True)
    create_task.add_argument("--title", default="")
    create_task.add_argument("--next-action", default="read")
    create_task.add_argument("--due-at", default="")
    create_task.add_argument("--recurrence", default="")

    update_task = subparsers.add_parser("update-task")
    update_task.add_argument("--postgres-dsn", required=True)
    update_task.add_argument("--task-id", required=True)
    update_task.add_argument("--status", required=True)
    update_task.add_argument("--next-action", default="")

    due_tasks = subparsers.add_parser("due-tasks")
    due_tasks.add_argument("--postgres-dsn", required=True)
    due_tasks.add_argument("--user-id", required=True)
    due_tasks.add_argument("--now", default="")

    advance_task = subparsers.add_parser("advance-recurring-task")
    advance_task.add_argument("--postgres-dsn", required=True)
    advance_task.add_argument("--task-id", required=True)

    return parser


def main() -> None:
    """Run admin CLI."""
    args = build_parser().parse_args()

    if args.command == "list-checkpoints":
        from retrieval_graph.graph import graph

        checkpoints = list_checkpoints(graph, args.thread_id)
        print(json.dumps([checkpoint.__dict__ for checkpoint in checkpoints], indent=2))
        return

    if args.command == "restore-checkpoint":
        from retrieval_graph.graph import graph

        state = restore_checkpoint(graph, args.thread_id, args.checkpoint_id)
        print(json.dumps({"restored_keys": sorted(state.keys())}, indent=2))
        return

    if args.command == "replay-trace":
        records = PostgresTraceLogger(args.postgres_dsn).replay(
            run_id=args.run_id,
            thread_id=args.thread_id,
        )
        if args.json:
            print(json.dumps([record.__dict__ for record in records], indent=2))
        else:
            print(replay_timeline(records))
        return

    if args.command == "create-task":
        task = PostgresTaskScheduler(args.postgres_dsn).create_reading_task(
            user_id=args.user_id,
            paper_id=args.paper_id,
            title=args.title,
            next_action=args.next_action,
            due_at=args.due_at,
            recurrence=args.recurrence,
        )
        print(json.dumps(task.__dict__, indent=2))
        return

    if args.command == "update-task":
        task = PostgresTaskScheduler(args.postgres_dsn).update_task_status(
            task_id=args.task_id,
            status=args.status,
            next_action=args.next_action,
        )
        print(json.dumps(task.__dict__, indent=2))
        return

    if args.command == "due-tasks":
        tasks = PostgresTaskScheduler(args.postgres_dsn).due_tasks(
            user_id=args.user_id,
            now=args.now,
        )
        print(json.dumps([task.__dict__ for task in tasks], indent=2))
        return

    if args.command == "advance-recurring-task":
        task = PostgresTaskScheduler(args.postgres_dsn).advance_recurring_task(
            task_id=args.task_id,
        )
        print(json.dumps(task.__dict__, indent=2))


if __name__ == "__main__":
    main()
