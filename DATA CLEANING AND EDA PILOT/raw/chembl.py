from chembl_webresource_client.new_client import new_client
molecule = new_client.molecule
drug_ind = new_client.drug_indication

# Fetch approved drugs:
approved = molecule.filter(max_phase=4).only('molecule_chembl_id', 'pref_name').all()

# Fetch indication data:
ind = drug_ind.all()  # You can filter or paginate as needed