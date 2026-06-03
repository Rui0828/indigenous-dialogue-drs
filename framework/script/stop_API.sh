#!/bin/bash

# Find and terminate the running uvicorn process
terminate_uvicorn() {
    UVICORN_PID=$(ps aux | grep 'uvicorn API:app' | grep -v grep | awk '{print $2}')
    if [ -n "$UVICORN_PID" ]; then
        echo "Terminating uvicorn process with PID: $UVICORN_PID"
        kill -9 $UVICORN_PID
    else
        echo "No uvicorn process found"
    fi
}

# Terminate the process occupying port 11008
terminate_port_process() {
    PORT_PID=$(ss -tulnp | grep ':11008' | grep -oP 'pid=\K\d+')
    if [ -n "$PORT_PID" ]; then
        echo "Terminating process on port 11008 with PID: $PORT_PID"
        kill -9 $PORT_PID
    else
        echo "No process found on port 11008"
    fi
}

# Run the termination functions
terminate_uvicorn
terminate_port_process

echo "API stop successfully!"
