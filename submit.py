"""Pack locally and show the Drive and dashboard steps for a RAWDet-7 entry."""
import sys

from prediction_zip import main


if __name__ == "__main__":
    main()
    print(
        "\nPacked locally. No file has been uploaded or submitted.\n"
        "1. Copy the organizer email shown under Submit predictions on the team dashboard.\n"
        "   https://l2s-workshop.github.io/cvpr2027/team-registration.html?mode=login\n"
        "2. Upload the ZIP to a registered team member's private My Drive.\n"
        "   https://drive.google.com/drive/my-drive\n"
        "3. Share only the ZIP. Keep General access Restricted, add the organizer as\n"
        "   Viewer and allow viewers to download and copy. Check the owner email against the roster.\n"
        "4. Copy the file link. Submit it with the 64-character SHA-256 and method details\n"
        "   on the dashboard. Keep the ZIP unchanged and accessible until scoring finishes.\n"
        "   https://github.com/shashankskagnihotri/l2s-rawdet7#upload-and-share-on-google-drive",
        file=sys.stderr,
    )
