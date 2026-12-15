# AXC Documentation

# To modify docs
* clone this repo
* edit the AXC master copy on google docs
* save the file onto sources.md in this directory
* run ./startup.sh  - This will create a local copy where you can edit the docs
* Check in the changes

* Ssh into the AXC docs server
* go into the the directory axc-backtesting/papers/governance
```
docker build
docker down
docker up
```

# How this works
This processes a markdown directory and then runs mystmd and generates a docker
image which serves the html.  This connects with a reverse proxy on the production
machine.
