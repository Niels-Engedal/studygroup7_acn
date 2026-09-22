# Advanced Cognitive Neuroscience Code Repository - Study Group 7

## Table of Contents


## Setup

### Installing the environment 
We shamelessly use Laura Bock Paulsen's setup script so:
Navigate to the repo root: 'work/{your member files}/studygroup7_acn'

Run the setup script:
```bash
bash setup_env.sh
```

Then activate the environment:
```bash
source env/bin/activate
```

### Freely copiable 'git_startup.sh' for setting up git (to allow pushing to git)
Copy the code down below to your own file called 'git_setup.sh' located in your memberfiles
```bash
#!/bin/bash

# ---------- GitHub / Git configuration ----------

PERSISTENT_SSH="/work/{your-memberfile-here}/.ssh"
KEY="$PERSISTENT_SSH/id_ed25519"

# Check that the persistent SSH key actually exists
if [ ! -f "$KEY" ]; then
    echo "ERROR: GitHub SSH key not found at:"
    echo "$KEY"
    exit 1
fi

# UCloud's ~/.ssh may disappear between runs, so recreate it
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"

# Link the persistent key into the normal SSH location
ln -sf "$KEY" "$HOME/.ssh/id_ed25519"
ln -sf "$KEY.pub" "$HOME/.ssh/id_ed25519.pub"

# Make sure the private key has suitable permissions
chmod 600 "$KEY"

# Tell SSH explicitly to use this key for GitHub
cat > "$HOME/.ssh/config" <<EOF
Host github.com
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    StrictHostKeyChecking accept-new
EOF

chmod 600 "$HOME/.ssh/config"

# ---------- Git identity ----------

git config --global user.name "{your git username here}"
git config --global user.email "{your git email here}"

echo "Git/GitHub setup complete."
```

## Repo Structure
Test ændring Niels

Test ændring Marie

Test niels 2