# Start from a lightweight official Python image -- this is the base
# layer everything else gets built on top of.
FROM python:3.11-slim

# All subsequent commands run from this directory inside the container.
WORKDIR /app

# Copy just the dependency list first, and install before copying the
# rest of the code. This is a deliberate ordering trick: Docker caches
# each step, so if you change your code but not your dependencies,
# rebuilding skips the slow `pip install` step entirely.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy everything else -- your actual application code.
COPY . .

# Streamlit's default port. This doesn't actually open the port by
# itself -- it's documentation for whoever runs the container, and
# required if you use `docker run -P` (capital P, auto-publish).
EXPOSE 8501

# The command that runs when the container starts.
# --server.address=0.0.0.0 is essential -- without it, Streamlit only
# listens on localhost INSIDE the container, which is unreachable from
# outside it, even with ports mapped correctly.
CMD ["streamlit", "run", "support_agent/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
