"""Run a loopback SLIM node for local Travel Agency development."""

import argparse
import asyncio


async def serve(port: int) -> None:
    import slim_bindings
    from slima2a import initialize_slim_service

    address = f"127.0.0.1:{port}"
    service = await initialize_slim_service()
    await service.run_server_async(slim_bindings.new_insecure_server_config(address))
    print(f"Local SLIM node listening at http://{address}", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        service.stop_server(address)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=46357)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    try:
        asyncio.run(serve(args.port))
    except ImportError:
        parser.error("Install requirements-slim.txt to start the local SLIM node.")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
