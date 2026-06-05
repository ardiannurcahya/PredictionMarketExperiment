import os
from py_clob_client_v2 import ClobClient, ApiCreds, BalanceAllowanceParams, AssetType, SignatureTypeV2

creds = ApiCreds(
    api_key=os.getenv('POLYMARKET_API_KEY'),
    api_secret=os.getenv('POLYMARKET_SECRET'),
    api_passphrase=os.getenv('POLYMARKET_PASSPHRASE')
)

client = ClobClient(
    host='https://clob.polymarket.com',
    chain_id=137,
    key=os.getenv('POLYGON_PRIVATE_KEY'),
    creds=creds,
    signature_type=SignatureTypeV2.POLY_1271,
    funder=os.getenv('POLYMARKET_FUNDER_ADDRESS')
)

print("--- DEBUGGING BALANCE & ALLOWANCE ---")
print("POLYMARKET_FUNDER_ADDRESS:", os.getenv('POLYMARKET_FUNDER_ADDRESS'))
print("POLYGON_PRIVATE_KEY Signer Address:", client.wallet_address if hasattr(client, "wallet_address") else "N/A")

# 1. Update/Sync allowance
print("\nSyncing with blockchain...")
try:
    res = client.update_balance_allowance(
        params=BalanceAllowanceParams(
            asset_type=AssetType.COLLATERAL,
            signature_type=SignatureTypeV2.POLY_1271.value
        )
    )
    print("Update Sync Response:", res)
except Exception as e:
    print("Update Sync failed:", e)

# 2. Get balance/allowance
print("\nFetching balance...")
try:
    res = client.get_balance_allowance(
        params=BalanceAllowanceParams(
            asset_type=AssetType.COLLATERAL,
            signature_type=SignatureTypeV2.POLY_1271.value
        )
    )
    print("Raw get_balance_allowance response:", res)
except Exception as e:
    print("Fetch balance failed:", e)
