#Specify the desired mount point
sudo apt update -y
sudo apt upgrade -y
sudo ubuntu-drivers autoinstall
sudo apt install build-essential -y
sudo apt install zsh git fonts-font-awesome gcc make acl ffmpeg -y
sudo apt install linux-headers-$(uname -r) libssl-dev libbz2-dev gcc make acpid dkms libglvnd-core-dev libglvnd0 libglvnd-dev dracut -y
sudo apt-get install build-essential gdb lcov pkg-config \
      libbz2-dev libffi-dev libgdbm-dev libgdbm-compat-dev liblzma-dev \
      libncurses5-dev libreadline6-dev libsqlite3-dev libssl-dev \
      lzma lzma-dev tk-dev uuid-dev zlib1g-dev -y
sudo apt install ubuntu-drivers-common -y

sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)"


git clone https://github.com/unixorn/fzf-zsh-plugin.git ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/fzf-zsh-plugin
git clone https://github.com/zsh-users/zsh-autosuggestions ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-autosuggestions
git clone https://github.com/zsh-users/zsh-syntax-highlighting.git ${ZSH_CUSTOM:-~/.oh-my-zsh/custom}/plugins/zsh-syntax-highlighting
git clone --depth=1 https://github.com/romkatv/powerlevel10k.git ${ZSH_CUSTOM:-$HOME/.oh-my-zsh/custom}/themes/powerlevel10k

p10k configure

ZSH_THEME="powerlevel10k/powerlevel10k"
plugins=(git fzf-zsh-plugin zsh-autosuggestions zsh-syntax-highlighting)



wget https://www.python.org/ftp/python/3.10.14/Python-3.10.14.tgz
tar -xf Python-3.10.14.tgz
cd Python-3.10.14
./configure -enable-optimizations
make -j$(nproc)
sudo make altinstall
sudo ln -s /usr/local/bin/python3.10 /usr/bin/python3.10



sudo apt update
sudo apt install nvidia-driver-
sudo apt update
sudo apt install nvidia-cuda-toolkit

sudo ubuntu-drivers list --gpgpu



wget https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda_12.4.0_550.54.14_linux.run
sudo sh cuda_12.4.0_550.54.14_linux.run

wget https://developer.download.nvidia.com/compute/cudnn/9.3.0/local_installers/cudnn-local-repo-ubuntu2404-9.3.0_1.0-1_amd64.deb
sudo dpkg -i cudnn-local-repo-ubuntu2404-9.3.0_1.0-1_amd64.deb
sudo cp /var/cudnn-local-repo-ubuntu2404-9.3.0/cudnn-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cudnn-cuda-12



sudo apt install



