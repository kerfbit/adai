# The Roku TV that deploy.sh installs on (TD-608): one place for its address, as tv_target.sh is for the
# Samsung TV. Sourced, not run. Override for one run with the environment, e.g. ROKU_IP=10.0.0.20 ./deploy.sh
ROKU_IP="${ROKU_IP:-192.168.1.35}"
