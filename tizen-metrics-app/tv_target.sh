# The Samsung TV that deploy.sh and get_tv_duid.sh talk to (TD-607): one place for its address.
# Sourced, not run. Override for one run with the environment, e.g. TV_IP=10.0.0.10 ./deploy.sh
TV_IP="${TV_IP:-192.168.1.17}"
TV_PORT="${TV_PORT:-26101}"
