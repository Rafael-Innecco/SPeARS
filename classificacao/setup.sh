# Extract the PETA dataset to the expected file location
# ZIP file needs to have been previously downloaded already provided because it is only available as a dropbox download

TARGET=data
FILENAME=PETA.zip

if [ ! -f "$FILENAME" ]; then
  echo "Please download PETA.zip FIRST"
  exit 0
fi

if [ ! -d "$TARGET" ]; then
  mkdir $TARGET
fi

cd $TARGET

cp ../$FILENAME .

unzip $FILENAME

rm $FILENAME
