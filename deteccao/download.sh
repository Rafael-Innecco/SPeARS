# Download the MOT17 dataset to the TARGET folder

TARGET=data
FILENAME=MOT17.zip

if [ ! -d "$TARGET" ]; then
  mkdir $TARGET
fi

cd $TARGET

wget -4 https://motchallenge.net/data/MOT17.zip

if [ ! -f "$FILENAME" ]; then
  echo "Download failed"
  exit 0
fi

unzip $FILENAME
