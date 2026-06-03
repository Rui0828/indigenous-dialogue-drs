#!/bin/bash

# Switch to the script's directory to keep paths consistent
cd "$(dirname "$0")"

# Move to the project root (this script lives in /script)
cd ..

# Check whether port 11008 is already in use
if ss -tulnp | grep -q ':11008'; then
    echo "Uvicorn server is already running on port 11008. No need to start it again."
else
    # Start the uvicorn service, logging output to nohup.out
    echo "Starting uvicorn server on port 11008..."
    nohup python -m uvicorn API:app --host '0.0.0.0' --port 11008 --reload &

    # Wait and check whether the service started successfully
    echo "Waiting for the server to start..."
    for i in {1..30}; do
        if ss -tulnp | grep -q ':11008'; then
            echo -e "\nUvicorn server started successfully on port 11008."
            exit 0
        fi
        echo -ne "Please wait... Server is starting (elapsed: $i sec) \r"
        sleep 1
    done

    # If it still hasn't started after 30 seconds, report an error
    echo -e "\nFailed to start uvicorn server on port 11008 after 30 seconds."
    exit 1
fi
